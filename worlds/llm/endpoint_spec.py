"""Endpoint discovery: what the reasoning and segmentation endpoints serve, read once at startup.

:func:`discover_and_install` runs at every process entry point (``worlds-bench``
and its ``--check``, the flight harness) before the first episode:

- ``GET <SEARCH_REASONER_URL>/models`` names the served model and its context
  window (``max_model_len``);
- every SAM replica the segmenter posts to (``SAM_SERVER_URL``, a
  comma-list, else its default) answers ``GET /health`` as a SAM service,
  all naming one model;
- the served model's tokenizer loads, since compaction sizes prompts with it;
- one strict ``json_schema`` request comes back with its reasoning and the
  schema's object, and with none at reasoning effort ``none``
  (:func:`probe_reasoning`).

Each GET is tried three times; the probe rides the transport's retries.

Anything amiss raises :class:`EndpointDiscoveryError` naming the URL and what
was seen. The resulting :class:`EndpointSpec` is installed once per process
(:func:`install_spec`; a worker installs its parent's) and read back with
:func:`spec`.

``SEARCH_ENDPOINT_SPEC_OVERRIDE=<model_id>:<max_model_len>`` pins the model on
an endpoint that lists several or reports no window: the id must be served,
and a window the endpoint reports must equal the pin.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

log = logging.getLogger(__name__)

#: Where discovery looks when ``SEARCH_REASONER_URL`` is unset.
DEFAULT_REASONER_URL = "http://127.0.0.1:8001/v1"

# Timeout of each GET discovery makes. A slow answer is tolerated, a hung one
# is not.
_PROBE_TIMEOUT_S = 15.0
# Each GET is tried this many times, the wait before retry ``k`` being
# ``_GET_BACKOFF_S * 2**k`` (1 s, then 2 s): a replica or router that drops
# one request does not stop the start.
_GET_TRIES = 3
_GET_BACKOFF_S = 1.0

#: Tokens of the window held back for a call's thinking and answer:
#: ``min(cap, window // 4)``, so a small window keeps a positive input budget.
OUTPUT_RESERVE_CAP = 40000

# Slack between the input budget and the window, absorbing client-vs-serve
# chat-template token skew.
_WINDOW_MARGIN_TOKENS = 1024

# The Reasoner cannot work in a smaller input budget.
_MIN_INPUT_BUDGET = 8000


class EndpointDiscoveryError(RuntimeError):
    """An endpoint fact could not be discovered, or diverged from what was
    pinned. Raised at process start, naming the URL and what was seen."""


@dataclass(frozen=True)
class EndpointOverride:
    """``SEARCH_ENDPOINT_SPEC_OVERRIDE``: the model id and window to pin."""

    model_id: str
    max_model_len: int


def parse_override(raw: str) -> EndpointOverride:
    """Parse the ``<model_id>:<max_model_len>`` override."""
    model_id, sep, window = (raw or "").strip().rpartition(":")
    if not sep or not model_id.strip() or not window.strip().isdigit():
        raise EndpointDiscoveryError(
            f"SEARCH_ENDPOINT_SPEC_OVERRIDE={raw!r} is malformed; expected "
            f"'<model_id>:<max_model_len>' (e.g. 'inkling-small:262144')"
        )
    return EndpointOverride(model_id=model_id.strip(), max_model_len=int(window.strip()))


@dataclass(frozen=True)
class EndpointSpec:
    """The discovered endpoint facts, frozen for the process lifetime."""

    #: The serve's OpenAI root, ending in ``/v1``: every chat call posts under it.
    base_url: str
    model_id: str
    max_model_len: int
    #: The tokenizer's Hugging Face repo or local directory, and the sha256 of
    #: the ``tokenizer.json`` and chat template it loaded: its identity
    #: wherever a host keeps it.
    tokenizer_name: str
    tokenizer_sha256: str | None = None
    #: The model every SAM replica's ``/health`` names ("" when none names one).
    sam_model_id: str = ""

    @property
    def input_budget(self) -> int:
        """The prompt tokens a call may send: the window less the output
        reserve (``min(OUTPUT_RESERVE_CAP, window // 4)``) and a margin."""
        reserve = min(OUTPUT_RESERVE_CAP, self.max_model_len // 4)
        return self.max_model_len - reserve - _WINDOW_MARGIN_TOKENS


def _get_json(url: str, *, bearer: str | None = None) -> object:
    """GET ``url`` and parse the JSON body, trying ``_GET_TRIES`` times; raise
    EndpointDiscoveryError on the last transport failure or HTTP error, or on
    a non-JSON body. ``bearer`` rides an Authorization header, as on the chat
    path."""
    req = urllib.request.Request(url)
    if bearer:
        req.add_header("Authorization", f"Bearer {bearer}")
    for attempt in range(_GET_TRIES):
        try:
            with urllib.request.urlopen(req, timeout=_PROBE_TIMEOUT_S) as resp:
                body = resp.read()
            break
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            if attempt + 1 == _GET_TRIES:
                raise EndpointDiscoveryError(
                    f"endpoint unreachable: GET {url} failed {_GET_TRIES} times ({exc})") from exc
            time.sleep(_GET_BACKOFF_S * 2**attempt)
    try:
        return json.loads(body)
    except ValueError as exc:
        raise EndpointDiscoveryError(f"endpoint returned non-JSON: GET {url} -> {body[:120]!r}") from exc


def _served_model(base_url: str, override: EndpointOverride | None) -> tuple[str, int]:
    """The served model's id and window off ``GET <base_url>/models``, or the
    pin, checked against what the endpoint serves."""
    url = f"{base_url}/models"
    payload = _get_json(url, bearer=os.environ.get("LLM_API_KEY") or None)
    data = payload.get("data") if isinstance(payload, dict) else None
    models = [m for m in data if isinstance(m, dict)] if isinstance(data, list) else []
    if not models:
        raise EndpointDiscoveryError(
            f"{url} returned no served models (data={data!r}): the server is up but serves nothing")
    windows = {str(m.get("id") or ""): m.get("max_model_len") for m in models}
    if override is not None:
        if override.model_id not in windows:
            raise EndpointDiscoveryError(
                f"SEARCH_ENDPOINT_SPEC_OVERRIDE names {override.model_id!r} but {url} serves "
                f"{list(windows)}: the pin does not match the live endpoint")
        served = windows[override.model_id]
        if served and int(served) != override.max_model_len:
            raise EndpointDiscoveryError(
                f"SEARCH_ENDPOINT_SPEC_OVERRIDE pins max_model_len={override.max_model_len} but "
                f"{url} reports {served} for {override.model_id!r}")
        return override.model_id, override.max_model_len
    pin = "set SEARCH_ENDPOINT_SPEC_OVERRIDE='<model_id>:<max_model_len>' to pin one"
    if len(models) != 1:
        raise EndpointDiscoveryError(
            f"{url} serves {len(models)} models ({list(windows)}); refusing to guess: {pin}")
    ((model_id, window),) = windows.items()
    if not model_id or not window:
        missing = "max_model_len" if model_id else "id"
        raise EndpointDiscoveryError(f"{url} reports no {missing} for its model {models[0]!r}: {pin}")
    return model_id, int(window)


def _sam_model(sam_url: str) -> str:
    """The model every SAM replica's ``/health`` names ("" when none does).

    A replica whose payload names a ``service`` without ``sam`` in it (a
    foreign server on the right port), or replicas naming different models,
    are refused."""
    model_ids: dict[str, str] = {}
    for url in (u.strip().rstrip("/") for u in sam_url.split(",") if u.strip()):
        try:
            payload = _get_json(f"{url}/health")
        except EndpointDiscoveryError as exc:
            raise EndpointDiscoveryError(f"service 'sam' failed its /health probe: {exc}") from exc
        payload = payload if isinstance(payload, dict) else {}
        service = str(payload.get("service") or "").lower()
        if service and "sam" not in service:
            raise EndpointDiscoveryError(
                f"service 'sam' at {url} answered /health as {service!r}: a reachable-but-WRONG "
                f"server; expected a service naming 'sam'")
        model_ids[url] = str(payload.get("model_id") or "")
    if len(set(model_ids.values())) > 1:
        raise EndpointDiscoveryError(f"service 'sam' replicas serve different models: {model_ids}")
    return next(iter(model_ids.values()), "")


#: The turns and tool a Reasoner's transcript carries, in the shape the
#: compactor sizes them (tool-call arguments parsed to a mapping): discovery
#: renders it once, so a template that cannot render any of them is refused
#: before a run starts.
_TEMPLATE_PROBE = {
    "messages": [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "u"},
        {"role": "assistant", "content": "", "reasoning_content": "r", "tool_calls": [
            {"id": "c0", "type": "function", "function": {"name": "find", "arguments": {"query": "q"}}}]},
        {"role": "tool", "tool_call_id": "c0", "content": "t"},
    ],
    "tools": [{"type": "function", "function": {
        "name": "find", "description": "d",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}}}}],
}


def _require_tokenizer(model_id: str) -> tuple[str, str]:
    """Load the tokenizer for ``model_id`` and render its chat template once
    over :data:`_TEMPLATE_PROBE`: its name and its identity
    (:func:`~worlds.llm.tokenizer.tokenizer_sha256`). A tokenizer that cannot
    load, or whose chat template cannot render that transcript, aborts here,
    naming the repo, instead of leaving compaction unable to size a
    prompt."""
    from worlds.llm.tokenizer import _hf_tokenizer_name, load_tokenizer, tokenizer_sha256

    tokenizer_name = _hf_tokenizer_name(model_id)
    try:
        tok = load_tokenizer(model_id)
    except RuntimeError as exc:
        raise EndpointDiscoveryError(str(exc)) from exc
    try:
        tok.apply_chat_template(_TEMPLATE_PROBE["messages"], tools=_TEMPLATE_PROBE["tools"],
                                add_generation_prompt=True, tokenize=False)
    except Exception as exc:  # noqa: BLE001 - any render failure refuses the tokenizer
        raise EndpointDiscoveryError(
            f"tokenizer {tokenizer_name!r} for served model {model_id!r} cannot render its chat "
            f"template ({type(exc).__name__}: {exc}). Point SEARCH_COMPACT_TOKENIZER_NAME at a "
            f"directory that carries the model's chat template."
        ) from exc
    return tokenizer_name, tokenizer_sha256(model_id)


def discover(
    base_url: str,
    sam_url: str = "",
    *,
    override: EndpointOverride | None = None,
) -> EndpointSpec:
    """Discover the endpoint facts, or raise :class:`EndpointDiscoveryError`.

    ``base_url`` is the reasoning endpoint, one URL with or without its
    ``/v1`` root; the serve balances its own replicas behind it, so a
    comma-list is refused. ``sam_url`` is the SAM replicas' comma-list, each
    probed when given.
    """
    url = str(base_url or "").strip().rstrip("/")
    if "," in url:
        raise EndpointDiscoveryError(
            f"SEARCH_REASONER_URL={base_url!r} is a comma-list: the reasoning endpoint is ONE "
            f"URL, and the serve balances its own replicas behind it")
    if url and not url.endswith("/v1"):
        url = f"{url}/v1"
    if not url:
        raise EndpointDiscoveryError("no reasoning endpoint to probe: SEARCH_REASONER_URL is empty")
    model_id, max_model_len = _served_model(url, override)
    sam_model_id = _sam_model(sam_url) if sam_url.strip() else ""
    tokenizer_name, tokenizer_sha256 = _require_tokenizer(model_id)
    found = EndpointSpec(
        base_url=url, model_id=model_id, max_model_len=max_model_len,
        tokenizer_name=tokenizer_name, tokenizer_sha256=tokenizer_sha256,
        sam_model_id=sam_model_id,
    )
    if found.input_budget < _MIN_INPUT_BUDGET:
        raise EndpointDiscoveryError(
            f"served window max_model_len={max_model_len} leaves input_budget="
            f"{found.input_budget}, below the {_MIN_INPUT_BUDGET}-token Reasoner minimum")
    return found


#: Discovery's structured request: a question a model answers after a short
#: thought, held to a strict schema as Interpret, Ask, the Examiner's verdict
#: and the Judge hold theirs.
_REASONING_PROBE = {
    "messages": [{"role": "user", "content": (
        "Three spiders and a beetle sit on a leaf. How many legs are on the "
        "leaf? Reply with the JSON object the schema asks for.")}],
    "response_format": {"type": "json_schema", "json_schema": {
        "name": "reasoning_probe",
        "strict": True,
        "schema": {"type": "object", "properties": {"answer": {"type": "integer"}},
                   "required": ["answer"], "additionalProperties": False},
    }},
}


#: The probe's reasoning effort, whatever the arm's: the probe tests the
#: serve's parser, and Inkling-Small does not think below about 0.9, the
#: effort sweep's lower rungs.
_PROBE_REASONING_EFFORT = "0.99"


def _probe_message(base_url: str, model_id: str, effort: str) -> dict:
    """The assistant message the serve answers :data:`_REASONING_PROBE` with
    at ``effort``, sent as the run's structured calls are sent (thinking on,
    no ``max_tokens``) through the transport's retries and the Reasoner's
    timeout."""
    import httpx

    from worlds.llm.http import TRANSIENT_CLIENT_STATUSES, post_chat_completion, reasoner_timeout_s
    from worlds.llm.sampling import thinking_sampling_kwargs

    url = f"{base_url}/chat/completions"
    body = {"model": model_id, **_REASONING_PROBE,
            **thinking_sampling_kwargs(temperature=1.0, reasoning_effort=effort)}
    try:
        timeout = reasoner_timeout_s()
    except ValueError as exc:
        raise EndpointDiscoveryError(str(exc)) from exc
    try:
        reply = post_chat_completion(base_url, os.environ.get("LLM_API_KEY") or None, body,
                                     timeout=timeout)
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        if status >= 500 or status in TRANSIENT_CLIENT_STATUSES:
            raise EndpointDiscoveryError(f"endpoint unreachable: POST {url} failed ({exc})") from exc
        raise EndpointDiscoveryError(
            f"POST {url} refused the probe at reasoning_effort={effort} "
            f"(HTTP {status}: {exc.response.text[:200]})") from exc
    except httpx.HTTPError as exc:
        raise EndpointDiscoveryError(f"endpoint unreachable: POST {url} failed ({exc})") from exc
    except ValueError as exc:
        raise EndpointDiscoveryError(f"endpoint returned non-JSON: POST {url} ({exc})") from exc
    choices = reply.get("choices") if isinstance(reply, dict) else None
    message = (choices[0] or {}).get("message") if choices else None
    return message if isinstance(message, dict) else {}


def _reasoning(message: dict) -> str:
    """The thought a reply carries, under either name a serve gives it, or
    left in the content as a leading think block (as the structured calls
    read it, ``structured_json``)."""
    from worlds.llm.structured_json import leading_think

    field = str(message.get("reasoning_content") or message.get("reasoning") or "").strip()
    return field or leading_think(str(message.get("content") or ""))


def probe_reasoning(base_url: str, model_id: str) -> None:
    """Refuse a serve whose strict ``json_schema`` answer carries no
    reasoning or no object the schema holds, that ignores the
    per-request reasoning effort, or that refuses the arm's.

    Sends :data:`_REASONING_PROBE` at reasoning effort 0.99. A serve that
    lets the model reason before the schema's grammar applies (SGLang 0.5.18
    with ``--reasoning-parser inkling``) returns the thought in
    ``message.reasoning_content`` (or ``message.reasoning``, or as a think
    block leading the content, which the structured calls skip). A serve whose
    grammar applies from the first token returns none, and would run
    Interpret, Ask, the Examiner's verdict and the Judge without thinking.
    ``usage.reasoning_tokens`` cannot tell the two apart: SGLang counts every
    token up to the first end-of-message, whatever the block held. The
    content, past any leading think block, must open with the schema's
    object, with an integer ``answer``.

    Then sends the same request at effort ``none``, where the model does not
    think: a reply that still carries reasoning comes from a serve that does
    not pass the request's ``reasoning_effort`` to the model (one exporting
    its own default, say), and the effort sweep and compaction set it per
    request.

    Last, when the arm's own effort (``SEARCH_SAMPLING_REASONING_EFFORT``)
    is neither, sends the request once more at it and refuses a serve that
    answers 4xx: a rung the serve refuses would fail every call of the arm.
    Only acceptance is checked there; the sweep's low rungs do not think.
    """
    from worlds.llm.structured_json import after_think, parse_structured_json

    url = f"{base_url}/chat/completions"
    message = _probe_message(base_url, model_id, _PROBE_REASONING_EFFORT)
    if not _reasoning(message):
        raise EndpointDiscoveryError(
            f"POST {url} (model {model_id!r}) answered a strict json_schema "
            f"request at reasoning_effort={_PROBE_REASONING_EFFORT} with no "
            f"reasoning (message.reasoning_content, message.reasoning, or a "
            f"leading think block in the content): this serve applies the schema's "
            f"grammar from the first token, so Interpret, Ask, the Examiner's "
            f"verdict and the Judge would answer without reasoning. Serve with "
            f"a reasoning parser that lets the model think first (SGLang 0.5.18: "
            f"--reasoning-parser inkling)"
        )
    content = str(message.get("content") or "")
    try:
        body = after_think(content)
        answer = parse_structured_json(body).get("answer") if body.startswith("{") else None
    except ValueError:
        answer = None
    if not isinstance(answer, int) or isinstance(answer, bool):
        raise EndpointDiscoveryError(
            f"POST {url} (model {model_id!r}) answered a strict json_schema request with "
            f"content {content[:120]!r}, not the schema's object (an integer 'answer'): this "
            f"serve does not hold an answer to its response_format, and Interpret, Ask, the "
            f"Examiner's verdict and the Judge send theirs the same way"
        )
    if _reasoning(_probe_message(base_url, model_id, "none")):
        raise EndpointDiscoveryError(
            f"POST {url} (model {model_id!r}) answered a request at reasoning_effort=none "
            f"with reasoning: the serve ignores the per-request reasoning_effort, and the "
            f"effort sweep and compaction depend on it. Serve without a default effort that "
            f"overrides the request's"
        )
    arm_effort = os.environ.get("SEARCH_SAMPLING_REASONING_EFFORT", "").strip()
    if arm_effort and arm_effort not in (_PROBE_REASONING_EFFORT, "none"):
        try:
            _probe_message(base_url, model_id, arm_effort)
        except EndpointDiscoveryError as exc:
            if str(exc).startswith("endpoint unreachable"):
                raise
            raise EndpointDiscoveryError(
                f"{exc}: the arm's effort, from the config's reasoning_effort "
                f"(or SEARCH_SAMPLING_REASONING_EFFORT)") from exc


def discover_and_install() -> EndpointSpec:
    """Discover, probe, install, and publish: what every process entry point calls.

    Reads ``SEARCH_REASONER_URL``, the SAM replicas the segmenter posts to
    (``detect_client.sam_endpoints``) and the override, sends the reasoning
    probe under the id every request is sent under, installs the spec, and
    exports the serve's root (``LLM_BASE_URL``) and the served id
    (``LLM_MODEL``) the transport reads. An ``LLM_MODEL`` already set wins:
    an operator naming the id by hand.
    """
    from worlds.perception.sam.detect_client import sam_endpoints

    override = os.environ.get("SEARCH_ENDPOINT_SPEC_OVERRIDE", "").strip()
    try:
        sam_url = ",".join(sam_endpoints())
    except ValueError as exc:
        raise EndpointDiscoveryError(str(exc)) from exc
    found = discover(
        os.environ.get("SEARCH_REASONER_URL", DEFAULT_REASONER_URL),
        sam_url,
        override=parse_override(override) if override else None,
    )
    probe_reasoning(found.base_url, os.environ.get("LLM_MODEL") or found.model_id)
    installed = install_spec(found)
    os.environ["LLM_BASE_URL"] = installed.base_url
    os.environ.setdefault("LLM_MODEL", installed.model_id)
    return installed


_SPEC: EndpointSpec | None = None
_SPEC_LOCK = threading.Lock()


def install_spec(new_spec: EndpointSpec) -> EndpointSpec:
    """Install the process-wide spec, once. Installing the same spec again
    is a no-op; a different one raises."""
    global _SPEC
    with _SPEC_LOCK:
        if _SPEC is None:
            _SPEC = new_spec
            log.info(
                "endpoint spec installed: model_id=%s max_model_len=%d input_budget=%d base_url=%s",
                new_spec.model_id, new_spec.max_model_len, new_spec.input_budget, new_spec.base_url,
            )
        elif _SPEC != new_spec:
            raise EndpointDiscoveryError(
                f"divergent second install_spec: installed={_SPEC} new={new_spec}")
        return _SPEC


def spec() -> EndpointSpec:
    """The installed spec; raises when no entry point installed one."""
    if _SPEC is None:
        raise EndpointDiscoveryError(
            "no EndpointSpec installed: the process entry point must run "
            "discover_and_install() before any consumer reads spec()")
    return _SPEC


def spec_installed() -> bool:
    """Whether a spec is installed (the run manifest records none otherwise)."""
    return _SPEC is not None
