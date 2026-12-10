"""gemini_video.codec: operations read, moved and written, without a server."""

import base64
import json
from typing import Any

import pytest

from stuntllm.core.directives import resolve_directive
from stuntllm.core.faults import ErrorKind
from stuntllm.core.jobs import JobBoard
from stuntllm.core.plan import ResponsePlan, build_plan
from stuntllm.core.response import Response
from stuntllm.protocols.base import IncomingRequest, RefusedError
from stuntllm.protocols.gemini_video.codec import FAILURE, GeminiVideoCodec, OperationRequest
from stuntllm.server import build_app
from stuntllm.tests.helpers import counter
from stuntllm.transports import samples

NOW = 1_700_000_000
JSON = (("content-type", "application/json"),)
NO_USAGE = {
    "input_tokens": 0,
    "output_tokens": 0,
    "cache_read_tokens": 0,
    "cache_write_tokens": 0,
    "reasoning_tokens": 0,
}
MODEL = "veo-3.1-generate-001"
VERTEX = f"projects/proj-1/locations/us-central1/publishers/google/models/{MODEL}"
BARE = f"publishers/google/models/{MODEL}"
"""Vertex AI's model with no project or location in front of it."""
GEMINI = f"models/{MODEL}"
ENCODED = base64.b64encode(samples.video().data).decode()
VERTEX_TYPES = (
    "type.googleapis.com/google.cloud.aiplatform.v1.PredictLongRunningMetadata",
    "type.googleapis.com/google.cloud.aiplatform.v1.PredictLongRunningResponse",
)
GEMINI_TYPES = (
    "type.googleapis.com/google.ai.generativelanguage.v1alpha.PredictLongRunningMetadata",
    "type.googleapis.com/google.ai.generativelanguage.v1alpha.PredictLongRunningResponse",
)
FILTERED = {"raiMediaFilteredCount": 0, "raiMediaFilteredReasons": []}
FORMS: dict[str, tuple[str, dict[str, str], dict[str, str]]] = {
    # An address form: the prefix of the routes that start and fetch an operation in it, the
    # parameters those routes give, and those a GET of an operation's name gives.
    "vertex": (
        "/v1beta1/projects/",
        {"project": "proj-1", "location": "us-central1", "model": MODEL},
        {"resource": VERTEX},
    ),
    "bare": ("/v1beta1/publishers/", {"model": MODEL}, {"resource": BARE}),
    "gemini": ("/v1beta/", {"model": MODEL}, {"model": MODEL}),
}


class Clock:
    def __init__(self, now: int = NOW) -> None:
        self.now = now

    def __call__(self) -> float:
        return float(self.now)


def make() -> tuple[GeminiVideoCodec, Clock]:
    """A codec whose clock stands still and whose operations are numbered: …001, …002."""
    clock = Clock()
    numbers = iter(range(1, 1000))
    board = JobBoard(clock=clock, wall=clock, token=lambda: f"{next(numbers):019d}")
    return GeminiVideoCodec(board), clock


CODEC, _ = make()


def incoming(
    operation: str, body: bytes = b"", *, form: str = "vertex", identifier: str = ""
) -> IncomingRequest:
    """A request to one operation of one address form, as the codec sees it once routed.
    `form` is `vertex` for a model in a project and a location, `bare` for Vertex AI's with no
    project, and `gemini` for the Gemini API's. `identifier` is the operation's id for a poll,
    and the file for a download."""
    prefix, of_start, of_poll = FORMS[form]
    # The download belongs to neither form: it is the one route under the Gemini API's
    # prefix that both may be asked for. A GET of an operation's name is one route for both
    # of Vertex AI's forms.
    if operation == "download":
        prefix = "/v1beta/"
    elif operation == "poll":
        prefix = "/v1beta/" if form == "gemini" else "/v1beta1/"
    route = next(
        item
        for item in CODEC.routes()
        if item.operation == operation and item.path.startswith(prefix)
    )
    params: dict[str, str]
    if operation in ("start", "fetch"):
        params = of_start
    elif operation == "poll":
        params = {**of_poll, "operation": identifier}
    else:
        params = {"file": identifier}
    return IncomingRequest(route.method, route.path, operation, params, (), JSON, body)


def served(
    codec: GeminiVideoCodec,
    request: IncomingRequest,
    header: str | None = None,
    **query: str,
) -> tuple[Response, ResponsePlan]:
    """What the server does with one request: parse, find the directive, settle, plan, encode."""
    described = codec.parse(request)
    resolved = resolve_directive(
        body=described.body_markers,
        query=tuple(query.items()),
        headers=(("x-stuntllm", header),) if header is not None else (),
    )
    plan = build_plan(
        resolved.directive,
        codec.settle(described, resolved.directive),
        channel=resolved.channel,
        token=counter(),
        now=NOW,
    )
    return codec.encode(plan), plan


def body_of(response: Response) -> dict[str, Any]:
    return json.loads(response.body)  # type: ignore[no-any-return]


def logged(plan: ResponsePlan) -> dict[str, Any] | None:
    """What the request log keeps for a plan: its usage when the answer is metered in seconds,
    and nothing when it is not."""
    metered = plan.request.carries_tokens or plan.request.seconds > 0
    return plan.usage.to_json() if metered else None


def start_body(prompt: str = "A cat walking", **parameters: Any) -> bytes:
    body: dict[str, Any] = {"instances": [{"prompt": prompt}]}
    if parameters:
        body["parameters"] = parameters
    return json.dumps(body).encode()


def start(
    codec: GeminiVideoCodec,
    header: str | None = None,
    form: str = "vertex",
    **options: Any,
) -> dict[str, Any]:
    """Start an operation: `prompt` and whatever `parameters` the request names."""
    prompt = options.pop("prompt", "A cat walking")
    request = incoming("start", start_body(prompt, **options), form=form)
    return body_of(served(codec, request, header)[0])


def ask(
    codec: GeminiVideoCodec,
    operation: dict[str, Any],
    header: str | None = None,
    *,
    form: str = "vertex",
    by: str = "fetch",
) -> Response:
    """Ask for an operation the way its form's client does: Vertex AI by `fetchPredictOperation`,
    the Gemini API by a GET of its name. `by` picks the other way round too."""
    identifier = operation["name"].rpartition("/")[2]
    body = json.dumps({"operationName": operation["name"]}).encode() if by == "fetch" else b""
    return served(codec, incoming(by, body, form=form, identifier=identifier), header)[0]


def download(codec: GeminiVideoCodec, identifier: str, header: str | None = None) -> Response:
    return served(codec, incoming("download", identifier=identifier), header)[0]


def dones(codec: GeminiVideoCodec, operation: dict[str, Any], asks: int, **way: Any) -> list[bool]:
    return [body_of(ask(codec, operation, **way))["done"] for _ in range(asks)]


# --- routes and parsing ---


def test_routes() -> None:
    models = "/v1beta1/projects/{project}/locations/{location}/publishers/google/models/{model}"
    bare = "/v1beta1/publishers/google/models/{model}"
    assert [(route.method, route.path) for route in CODEC.routes()] == [
        ("POST", models + ":predictLongRunning"),
        ("POST", models + ":fetchPredictOperation"),
        ("POST", bare + ":predictLongRunning"),
        ("POST", bare + ":fetchPredictOperation"),
        ("GET", "/v1beta1/{resource...}/operations/{operation}"),
        ("POST", "/v1beta/models/{model}:predictLongRunning"),
        ("GET", "/v1beta/models/{model}/operations/{operation}"),
        ("GET", "/v1beta/files/{file}:download"),
    ]
    assert CODEC.name == "gemini_video"


def test_the_path_with_no_project_is_this_codecs_and_not_vertex_ais() -> None:
    """`vertex_ai` serves a publisher's model with no project in the path too, for
    `generateContent` and its siblings. On that path a video method is this codec's, with more
    of the path written out, and the text methods stay where they were."""
    app = build_app()
    model = "/v1beta1/publishers/google/models/" + MODEL
    for method, path in (
        ("POST", model + ":predictLongRunning"),
        ("POST", model + ":fetchPredictOperation"),
        ("GET", model + "/operations/123"),
        ("GET", "label/" + model + "/operations/123"),
    ):
        routed = app.route(method, path)
        assert routed is not None, path
        assert routed.codec.name == "gemini_video", path
    text = app.route("POST", model + ":generateContent")
    assert text is not None
    assert text.codec.name == "vertex_ai"


def test_vertex_ai_with_no_project_in_the_path_takes_the_same_answers() -> None:
    """An operation started on the path with no project is named by what that path says, and
    `fetchPredictOperation` and a GET of its name both find it there."""
    codec, _ = make()
    operation = start(codec, form="bare", durationSeconds=8)
    identifier = operation["name"].rpartition("/")[2]
    assert operation == {
        "name": f"{BARE}/operations/{identifier}",
        "done": False,
        "metadata": {
            "@type": VERTEX_TYPES[0],
            "model": BARE,
            "genericMetadata": {
                "createTime": "2023-11-14T22:13:20Z",
                "updateTime": "2023-11-14T22:13:20Z",
            },
        },
    }
    response, plan = served(
        codec,
        incoming("fetch", json.dumps({"operationName": operation["name"]}).encode(), form="bare"),
    )
    done = body_of(response)
    assert (done["name"], done["done"], done["metadata"]["model"]) == (
        operation["name"],
        True,
        BARE,
    )
    assert done["response"]["@type"] == VERTEX_TYPES[1]
    assert base64.b64decode(done["response"]["videos"][0]["bytesBase64Encoded"]) == (
        samples.video().data
    )
    # The request that finds the operation done is the one its seconds are logged on.
    assert logged(plan) == {**NO_USAGE, "seconds": 8}
    response, plan = served(codec, incoming("poll", form="bare", identifier=identifier))
    assert (body_of(response), logged(plan)) == (done, None)
    # It moves like any operation: a pending one stays for the polls asked for, by either way.
    codec, _ = make()
    operation = start(codec, form="bare", prompt="a [[stuntllm:job=pending, polls=2]]")
    assert dones(codec, operation, 3, form="bare") == [False, False, True]
    codec, _ = make()
    operation = start(codec, form="bare", header="job=pending, polls=2")
    assert dones(codec, operation, 3, form="bare", by="poll") == [False, False, True]


def test_an_operation_is_found_by_the_whole_of_its_name_whatever_the_path_started_it() -> None:
    """An operation started on one of Vertex AI's paths is not found on the other by its id."""
    for started, asked in (("bare", VERTEX), ("vertex", BARE)):
        codec, _ = make()
        operation = start(codec, form=started)
        identifier = operation["name"].rpartition("/")[2]
        wrong = f"{asked}/operations/{identifier}"
        request = incoming("fetch", json.dumps({"operationName": wrong}).encode(), form=started)
        response = served(codec, request)[0]
        assert (response.status, body_of(response)["error"]) == (404, not_found(wrong))


def test_a_start_is_read_from_its_body() -> None:
    described = CODEC.parse(
        incoming(
            "start", start_body("A cat walking", durationSeconds=8, aspectRatio="16:9", seed=7)
        )
    )
    assert isinstance(described, OperationRequest)
    assert described.started is not None
    assert described.started.model_dump() == {
        "model": VERTEX,
        "prompt": "A cat walking",
        "seconds": 8,
        "form": "vertex",
    }
    assert (described.model, described.operation, described.carries_tokens) == (
        MODEL,
        "start",
        False,
    )
    # Only the prompt is kept, and a marker may sit in any text of the body.
    assert described.body_markers == ("A cat walking", "16:9")
    gemini = CODEC.parse(incoming("start", start_body("a dog"), form="gemini"))
    assert isinstance(gemini, OperationRequest)
    assert gemini.started is not None
    assert (gemini.started.model, gemini.started.seconds, gemini.started.form) == (
        GEMINI,
        None,
        "gemini",
    )
    # A marker in the prompt is not repeated by the operation.
    marked = CODEC.parse(incoming("start", start_body("A cat [[stuntllm:job=fail]]")))
    assert isinstance(marked, OperationRequest)
    assert marked.started is not None
    assert (marked.started.prompt, marked.body_markers) == (
        "A cat ",
        ("A cat [[stuntllm:job=fail]]",),
    )


def test_a_start_that_cannot_be_read_is_refused() -> None:
    cases: list[tuple[bytes, str]] = [
        (b"", "instances"),
        (b'{"parameters": {}}', "instances\\[0\\]\\.prompt"),
        (b'{"instances": [{"prompt": ""}]}', "instances\\[0\\]\\.prompt"),
        (b'{"instances": [{"prompt": 4}]}', "instances\\[0\\]\\.prompt"),
        (
            b'{"instances": [{"prompt": "a cat"}], "parameters": 8}',
            "`parameters` must be an object",
        ),
        (
            b'{"instances": [{"prompt": "a cat"}], "parameters": []}',
            "`parameters` must be an object",
        ),
        (
            b'{"instances": [{"prompt": "a cat"}], "parameters": {"durationSeconds": 7.5}}',
            "whole number of seconds",
        ),
        (
            b'{"instances": [{"prompt": "a cat"}], "parameters": {"durationSeconds": true}}',
            "whole number of seconds",
        ),
        (
            b'{"instances": [{"prompt": "a cat"}], "parameters": {"durationSeconds": 0}}',
            "whole number of seconds",
        ),
        (
            b'{"instances": [{"prompt": "a cat"}], "parameters": {"durationSeconds": "8"}}',
            "whole number of seconds",
        ),
    ]
    for body, message in cases:
        with pytest.raises(RefusedError, match=message) as caught:
            CODEC.parse(incoming("start", body))
        assert caught.value.kind is ErrorKind.INVALID_REQUEST, body
    for body in (b'{"operationName": ""}', b'{"operation": "x"}', b"", b'{"operationName": 4}'):
        with pytest.raises(RefusedError, match="operationName"):
            CODEC.parse(incoming("fetch", body))


def test_a_poll_and_a_download_name_their_operation() -> None:
    described = CODEC.parse(incoming("poll", identifier="123"))
    assert isinstance(described, OperationRequest)
    assert (described.operation, described.name, described.carries_tokens) == (
        "poll",
        f"{VERTEX}/operations/123",
        False,
    )
    gemini = CODEC.parse(incoming("poll", form="gemini", identifier="123"))
    assert isinstance(gemini, OperationRequest)
    assert gemini.name == f"{GEMINI}/operations/123"
    fetched = CODEC.parse(incoming("fetch", b'{"operationName": "a/b"}'))
    assert isinstance(fetched, OperationRequest)
    assert (fetched.operation, fetched.name) == ("fetch", "a/b")
    file = CODEC.parse(incoming("download", identifier="123"))
    assert isinstance(file, OperationRequest)
    assert (file.operation, file.file, file.name) == ("download", "123", "")


# --- one operation: the states a client sees, in order ---


def test_an_operation_is_not_done_then_done_on_the_first_request_that_asks() -> None:
    codec, _ = make()
    operation = start(codec, durationSeconds=8)
    identifier = f"{1:019d}"
    assert operation == {
        "name": f"{VERTEX}/operations/{identifier}",
        "done": False,
        "metadata": {
            "@type": VERTEX_TYPES[0],
            "model": VERTEX,
            "genericMetadata": {
                "createTime": "2023-11-14T22:13:20Z",
                "updateTime": "2023-11-14T22:13:20Z",
            },
        },
    }
    video = {
        "gcsUri": f"gs://stuntllm/{identifier}.mp4",
        "bytesBase64Encoded": ENCODED,
        "mimeType": "video/mp4",
    }
    response, plan = served(
        codec, incoming("fetch", json.dumps({"operationName": operation["name"]}).encode())
    )
    assert response.headers[0] == ("content-type", "application/json")
    assert body_of(response) == {
        **operation,
        "done": True,
        "response": {"@type": VERTEX_TYPES[1], "videos": [video], **FILTERED},
    }
    # The request that finds the operation done is the one its seconds are logged on.
    assert (plan.request.seconds, plan.request.carries_tokens) == (8, False)
    assert logged(plan) == {**NO_USAGE, "seconds": 8}
    # A GET of its name finds the same operation, and carries nothing.
    response, plan = served(codec, incoming("poll", identifier=identifier))
    assert body_of(response) == {
        **operation,
        "done": True,
        "response": {"@type": VERTEX_TYPES[1], "videos": [video], **FILTERED},
    }
    assert (plan.request.seconds, logged(plan)) == (0, None)
    # So does the request that starts an operation.
    _, plan = served(codec, incoming("start", start_body("a dog")))
    assert (plan.request.seconds, logged(plan)) == (0, None)


def test_pending_keeps_an_operation_in_progress_for_the_polls_asked() -> None:
    codec, _ = make()
    operation = start(codec, "job=pending, polls=2")
    assert dones(codec, operation, 4) == [False, False, True, True]
    # A GET of its name moves the operation like the fetch does.
    codec, _ = make()
    operation = start(codec, "job=pending, polls=2")
    assert dones(codec, operation, 3, by="poll") == [False, False, True]


def test_a_directive_on_a_later_request_decides_what_it_finds() -> None:
    codec, _ = make()
    operation = start(codec, "job=pending, polls=50")
    assert dones(codec, operation, 3) == [False] * 3
    assert body_of(ask(codec, operation, "job=complete"))["done"] is True
    # Asking for the course the operation already has does not restart its polls.
    codec, _ = make()
    operation = start(codec, "job=pending, polls=2")
    assert dones(codec, operation, 3) == [False, False, True]
    assert [body_of(ask(codec, operation, "job=pending, polls=5"))["done"] for _ in range(2)] == [
        True,
        True,
    ]


def test_pending_ms_holds_an_operation_until_its_time_has_come() -> None:
    codec, clock = make()
    operation = start(codec, "job=pending, pending_ms=5000")
    assert dones(codec, operation, 3) == [False] * 3
    clock.now += 5
    assert dones(codec, operation, 2) == [True] * 2


def test_a_marker_in_the_prompt_sets_the_course() -> None:
    codec, _ = make()
    operation = start(codec, prompt='A cat walking [[stuntllm:{"job": "pending", "polls": 2}]]')
    assert dones(codec, operation, 3) == [False, False, True]
    # A marker in the prompt wins over a directive in a header.
    codec, _ = make()
    operation = start(codec, "job=complete", prompt="A cat walking [[stuntllm:job=fail]]")
    failed = body_of(ask(codec, operation))
    assert (failed["done"], failed["error"]["code"]) == (True, 3)


def test_an_operation_that_did_not_succeed_says_how_it_ended() -> None:
    codec, _ = make()
    operation = start(codec, "job=fail, job_error=The prompt was refused.")
    failed = body_of(ask(codec, operation))
    assert (failed["done"], failed["error"], "response" in failed) == (
        True,
        {"code": 3, "message": "The prompt was refused.", "status": "INVALID_ARGUMENT"},
        False,
    )
    operation = start(codec, "job=fail")
    assert body_of(ask(codec, operation))["error"]["message"] == FAILURE[2]
    # An operation that ended any other way is done too, with an error and no video.
    operation = start(codec, "job=expire")
    ended = body_of(ask(codec, operation))
    assert (ended["done"], "response" in ended, ended["error"]["status"]) == (
        True,
        False,
        "INVALID_ARGUMENT",
    )


def test_the_gemini_api_form_names_its_state_and_a_download_of_its_video() -> None:
    codec, _ = make()
    operation = start(codec, form="gemini", durationSeconds=8)
    identifier = operation["name"].rpartition("/")[2]
    assert operation == {
        "name": f"{GEMINI}/operations/{identifier}",
        "done": False,
        "metadata": {"@type": GEMINI_TYPES[0], "state": "PROCESSING", "progressPercent": 0},
    }
    response, plan = served(codec, incoming("poll", form="gemini", identifier=identifier))
    assert body_of(response) == {
        "name": f"{GEMINI}/operations/{identifier}",
        "done": True,
        "metadata": {"@type": GEMINI_TYPES[0], "state": "SUCCEEDED", "progressPercent": 100},
        "response": {
            "@type": GEMINI_TYPES[1],
            "generateVideoResponse": {
                "generatedSamples": [
                    {
                        "video": {
                            "uri": f"/v1beta/files/{identifier}:download?alt=media",
                            "encodedVideo": ENCODED,
                            "encoding": "video/mp4",
                        }
                    }
                ],
                **FILTERED,
            },
        },
    }
    assert logged(plan) == {**NO_USAGE, "seconds": 8}
    # While it is in progress the form says so, by a GET of its name too.
    codec, _ = make()
    operation = start(codec, "job=pending, polls=1", form="gemini")
    running = body_of(ask(codec, operation, form="gemini", by="poll"))
    assert (running["done"], running["metadata"]["state"]) == (False, "PROCESSING")
    done = body_of(ask(codec, operation, form="gemini", by="poll"))
    assert (done["done"], done["metadata"]["state"]) == (True, "SUCCEEDED")
    # And when it failed it says FAILED, with the error beside it.
    operation = start(codec, "job=fail", form="gemini")
    failed = body_of(ask(codec, operation, form="gemini", by="poll"))
    assert (failed["done"], failed["metadata"]["state"], failed["error"]["message"]) == (
        True,
        "FAILED",
        FAILURE[2],
    )


def test_a_download_hands_out_the_sample_video_of_a_done_operation() -> None:
    codec, _ = make()
    operation = start(codec, form="gemini", durationSeconds=4)
    identifier = operation["name"].rpartition("/")[2]
    pending = download(codec, identifier, "job=pending, polls=5")
    assert pending.status == 404
    assert body_of(pending)["error"] == {
        "code": 404,
        "message": f"Operation '{identifier}' has no video yet: it is not done.",
        "status": "NOT_FOUND",
    }
    served(codec, incoming("poll", form="gemini", identifier=identifier), "job=complete")
    response, plan = served(codec, incoming("download", identifier=identifier))
    assert (response.status, response.headers[0]) == (200, ("content-type", "video/mp4"))
    assert response.body == samples.video().data
    assert plan.request.seconds == 0, "a download is not metered"
    # A download that finds the operation done is what its seconds are logged on.
    codec, _ = make()
    operation = start(codec, form="gemini", durationSeconds=8)
    _, plan = served(codec, incoming("download", identifier=operation["name"].rpartition("/")[2]))
    assert logged(plan) == {**NO_USAGE, "seconds": 8}


UNSTARTED = "models/none/operations/0"
"""An operation whose name no request ever started."""
UNSTARTED_BARE = "publishers/google/models/none/operations/0"
"""The same on Vertex AI's path with no project."""


def test_an_operation_the_mock_never_started_is_not_found() -> None:
    for request, named in (
        (incoming("poll", identifier="0"), f"{VERTEX}/operations/0"),
        (incoming("poll", form="bare", identifier="0"), f"{BARE}/operations/0"),
        (incoming("poll", form="gemini", identifier="0"), f"{GEMINI}/operations/0"),
        (incoming("fetch", b'{"operationName": "models/none/operations/0"}'), UNSTARTED),
        (
            incoming(
                "fetch",
                b'{"operationName": "publishers/google/models/none/operations/0"}',
                form="bare",
            ),
            UNSTARTED_BARE,
        ),
        (incoming("download", identifier="0"), "0"),
    ):
        response = served(CODEC, request)[0]
        assert response.status == 404
        assert body_of(response)["error"] == not_found(named)
    # An operation is found only by the whole of its name: its id under another resource is
    # not it.
    codec, _ = make()
    operation = start(codec)
    identifier = operation["name"].rpartition("/")[2]
    other = served(codec, incoming("poll", form="gemini", identifier=identifier))[0]
    assert (other.status, body_of(other)["error"]) == (
        404,
        not_found(f"{GEMINI}/operations/{identifier}"),
    )


def not_found(named: str) -> dict[str, Any]:
    return {
        "code": 404,
        "message": f"Operation '{named}' was not found.",
        "status": "NOT_FOUND",
    }


def test_an_operation_with_no_duration_named_is_not_metered() -> None:
    codec, _ = make()
    start(codec)
    _, plan = served(codec, incoming("poll", identifier="1"))
    assert (plan.request.seconds, logged(plan)) == (0, None)


def test_reset_forgets_every_operation() -> None:
    codec, _ = make()
    operation = start(codec)
    assert len(codec.jobs) == 1
    codec.reset()
    assert (len(codec.jobs), ask(codec, operation).status) == (0, 404)


def test_errors_are_in_googles_format() -> None:
    limited = CODEC.error(ErrorKind.RATE_LIMIT, retry_after=7)
    assert (limited.status, dict(limited.headers)["retry-after"]) == (429, "7")
    assert body_of(limited)["error"] == {
        "code": 429,
        "message": "Resource has been exhausted (e.g. check quota).",
        "status": "RESOURCE_EXHAUSTED",
    }
    for kind, status, name in (
        (ErrorKind.INVALID_REQUEST, 400, "INVALID_ARGUMENT"),
        (ErrorKind.UNAUTHORIZED, 401, "UNAUTHENTICATED"),
        (ErrorKind.CONTEXT_TOO_LONG, 400, "INVALID_ARGUMENT"),
        (ErrorKind.OVERLOADED, 503, "UNAVAILABLE"),
        (ErrorKind.SERVER_ERROR, 500, "INTERNAL"),
    ):
        response = CODEC.error(kind)
        assert (response.status, body_of(response)["error"]["status"]) == (status, name), kind
        assert dict(response.headers).keys() == {"content-type"}
    refused = CODEC.error(ErrorKind.INVALID_REQUEST, "the body must be a JSON object")
    assert body_of(refused)["error"]["message"] == "the body must be a JSON object"
