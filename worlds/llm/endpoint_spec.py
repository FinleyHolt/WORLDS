"""Endpoint discovery: what the reasoning and segmentation endpoints serve, read once at startup.

:func:`discover_and_install` runs at every process entry point (``worlds-bench``
and its ``--check``, the flight harness) before the first episode:

- ``GET <SEARCH_REASONER_URL>/models`` names the served model and its context
  window (``max_model_len``);
- every SAM replica the segmenter posts to (``SAM_SERVER_URL``, a
  comma-list, else its default) answers ``GET /health`` as a SAM service,
  all naming one model;
- the served model has a card (``model_card``), and its tokenizer loads,
  since compaction sizes prompts with it;
- one strict ``json_schema`` request comes back with its reasoning and the
  schema's object, and with none with thinking off (:func:`probe_reasoning`).

Anything amiss raises :class:`EndpointDiscoveryError` naming the URL and what
was seen. The :class:`EndpointSpec` is installed once per process
(:func:`install_spec`) and read back with :func:`spec`.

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

from worlds.llm.model_card import ModelCard, card_for

log = logging.getLogger(__name__)

#: Where discovery looks when ``SEARCH_REASONER_URL`` is unset.
DEFAULT_REASONER_URL = "http://127.0.0.1:8001/v1"

_PROBE_TIMEOUT_S = 15.0
# Each GET is tried this many times, waiting ``_GET_BACKOFF_S * 2**k`` before retry k.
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
    #: The tokenizer's HF repo or local directory, and the sha256 of the
    #: ``tokenizer.json`` and chat template it loaded.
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
    EndpointDiscoveryError on the last failure or on a non-JSON body."""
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
    Refuses a foreign ``service`` and replicas naming different models."""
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


#: A Reasoner transcript in the shape the compactor sizes (tool-call arguments
#: as a mapping); a chat template that cannot render it is refused at start.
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
    """Load ``model_id``'s tokenizer and render :data:`_TEMPLATE_PROBE` once;
    return its name and sha256, or raise naming the repo."""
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

    ``base_url`` is one reasoning URL, with or without ``/v1`` (a comma-list
    is refused); ``sam_url`` is the SAM replicas' comma-list.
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
    _card(model_id)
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


def _card(model_id: str) -> ModelCard:
    """The served model's card, or :class:`EndpointDiscoveryError`."""
    try:
        return card_for(model_id)
    except ValueError as exc:
        raise EndpointDiscoveryError(str(exc)) from exc


#: A question answered after a short thought, under a strict schema like the
#: run's structured calls.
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


def _probe_message(base_url: str, model_id: str, card: ModelCard, effort: str) -> dict:
    """The assistant message answering :data:`_REASONING_PROBE` at ``effort``,
    sent as the run's structured calls are (transport retries, Reasoner timeout)."""
    import httpx

    from worlds.llm.http import TRANSIENT_CLIENT_STATUSES, post_chat_completion, reasoner_timeout_s
    from worlds.llm.sampling import thinking_sampling_kwargs

    url = f"{base_url}/chat/completions"
    body = {"model": model_id, **_REASONING_PROBE,
            **thinking_sampling_kwargs(temperature=1.0, reasoning_effort=effort, card=card)}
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
    """The thought a reply carries: ``reasoning_content``, ``reasoning``, or a
    leading think block in the content."""
    from worlds.llm.structured_json import leading_think

    field = str(message.get("reasoning_content") or message.get("reasoning") or "").strip()
    return field or leading_think(str(message.get("content") or ""))


def probe_reasoning(base_url: str, model_id: str, card: ModelCard) -> None:
    """Refuse a serve whose strict ``json_schema`` answer carries no
    reasoning or no object the schema holds, that ignores the
    per-request thinking switch, or that refuses the arm's effort, and an
    arm effort the served model's ``card`` does not take.

    1. At the card's probe effort (Inkling 0.99, Qwen3.8-Flash-Next
       xhigh, Gemma 4 26B-A4B high)
       the reply must carry reasoning (:func:`_reasoning`) and content
       opening with the schema's object (an integer ``answer``). A serve
       whose grammar applies from the first token (no reasoning parser such
       as SGLang 0.5.18's ``--reasoning-parser inkling``) returns none.
       ``usage.reasoning_tokens`` cannot tell the two apart.
    2. At effort ``none`` (the card's thinking-off fields) the reply must
       carry no reasoning, else the serve ignores the per-request switch.
    3. The arm's own effort, when neither, must not be answered 4xx (only
       acceptance is checked).
    """
    from worlds.llm.structured_json import after_think, parse_structured_json

    url = f"{base_url}/chat/completions"
    arm_effort = os.environ.get("SEARCH_SAMPLING_REASONING_EFFORT", "").strip()
    if arm_effort and not card.takes(arm_effort):
        raise EndpointDiscoveryError(
            f"the arm's reasoning_effort={arm_effort} (the config's reasoning_effort, or "
            f"SEARCH_SAMPLING_REASONING_EFFORT) is not one served model {model_id!r} takes: "
            f"its card ({card.tokenizer}) takes {'|'.join(card.efforts or ())}, or none "
            f"for thinking off")
    probe_effort = card.probe_effort
    message = _probe_message(base_url, model_id, card, probe_effort)
    if not _reasoning(message):
        raise EndpointDiscoveryError(
            f"POST {url} (model {model_id!r}) answered a strict json_schema "
            f"request at reasoning_effort={probe_effort} with no "
            f"reasoning (message.reasoning_content, message.reasoning, or a "
            f"leading think block in the content): this serve applies the schema's "
            f"grammar from the first token, so Interpret, Ask, the Examiner's "
            f"verdict and the Judge would answer without reasoning. Serve with "
            f"a reasoning parser that lets the model think first (SGLang: "
            f"--reasoning-parser inkling for Inkling, qwen3 for Qwen3.8-Flash-Next, "
            f"gemma4 for Gemma 4 26B-A4B)"
        )
    content = str(message.get("content") or "")
    try:
        body = after_think(content)
        answer = parse_structured_json(body)[0].get("answer") if body.startswith("{") else None
    except ValueError:
        answer = None
    if not isinstance(answer, int) or isinstance(answer, bool):
        raise EndpointDiscoveryError(
            f"POST {url} (model {model_id!r}) answered a strict json_schema request with "
            f"content {content[:120]!r}, not the schema's object (an integer 'answer'): this "
            f"serve does not hold an answer to its response_format, and Interpret, Ask, the "
            f"Examiner's verdict and the Judge send theirs the same way"
        )
    if _reasoning(_probe_message(base_url, model_id, card, "none")):
        raise EndpointDiscoveryError(
            f"POST {url} (model {model_id!r}) answered a request with thinking off "
            f"({card.thinking_off}) with reasoning: the serve ignores the per-request "
            f"{', '.join(card.thinking_off)}, and the effort sweep and compaction depend "
            f"on it. Serve without a default that overrides the request's"
        )
    if arm_effort and arm_effort not in (probe_effort, "none"):
        try:
            _probe_message(base_url, model_id, card, arm_effort)
        except EndpointDiscoveryError as exc:
            if str(exc).startswith("endpoint unreachable"):
                raise
            raise EndpointDiscoveryError(
                f"{exc}: the arm's effort, from the config's reasoning_effort "
                f"(or SEARCH_SAMPLING_REASONING_EFFORT)") from exc


def discover_and_install() -> EndpointSpec:
    """Discover, probe, install, and export ``LLM_BASE_URL`` / ``LLM_MODEL``
    (an ``LLM_MODEL`` already set wins): what every process entry point calls."""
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
    probe_reasoning(found.base_url, os.environ.get("LLM_MODEL") or found.model_id,
                    _card(found.model_id))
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
