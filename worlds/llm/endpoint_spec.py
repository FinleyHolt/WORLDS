"""Server-discovered endpoint facts: one probe, one owner, fail loud.

``EndpointSpec`` is THE authority for every served-LLM and
perception-service endpoint fact — which model is served, how big its
context window is, which service URLs answer. The facts are DISCOVERED
from the live endpoints by :func:`discover` (``GET {url}/v1/models`` +
per-service ``GET {url}/health``) exactly once per process, at startup,
before any inference or perception call. Client-side guesses (a YAML
model name, a hardcoded window constant, an env pin) do not exist; the
only human inputs are the URLs themselves (WHERE to connect) and — for
offline/replay or an endpoint that reports no window — an explicit, loud pin funneled
through the same type.

Any divergence raises :class:`EndpointDiscoveryError` at process start,
naming the URL and exactly what was seen — never a silent per-call
404/400 cascade minutes into episode 0.

Usage at a process entry point (after the compute-profile env applies)::

    from worlds.llm.endpoint_spec import discover_from_env, install_spec
    install_spec(discover_from_env())

Hot-path consumers receive the spec by explicit injection (the compiler
threads it into the reasoner); the few genuinely off-tree consumers read
the installed singleton back via :func:`spec`, which raises when no
install happened (a forgotten install fails loud, never defaults).

Escape hatches (explicit, never inferred):

  ``SEARCH_ENDPOINT_OFFLINE=1``
      Offline / replay: no endpoint to probe. :func:`discover` then
      REQUIRES an explicit pin (``SEARCH_ENDPOINT_SPEC_OVERRIDE``) —
      an offline run cannot probe, so it must declare the window it
      emulates.
  ``SEARCH_ENDPOINT_SPEC_OVERRIDE=<model_id>:<max_model_len>``
      Endpoint serving several models (or omitting ``max_model_len``).
      When the endpoint IS reachable the override's ``model_id`` is still
      cross-checked against the served ids — the override never bypasses
      the live check. A LoRA arm pins SGLang's ``<base>:<adapter>`` form
      (``<base>:<adapter>:<max_model_len>``): both components must be
      served ids, and requests then carry the full colon form, which is
      what routes them through the adapter.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

log = logging.getLogger(__name__)


# Probe timeout per URL. Discovery runs once at startup; a slow answer is
# tolerated, a hung one is not.
_PROBE_TIMEOUT_S = 15.0

# Output reserve cap: tokens held back for the current turn's thinking +
# completion. ``min(cap, window // 4)`` keeps a small window from going
# negative (a flat 40,000 on a 32,768 window would).
OUTPUT_RESERVE_CAP = 40000

# Defensive floor on the request ``max_tokens`` pin: a long thinking
# completion's size, so a small window cannot truncate a long
# thinking turn into a malformed/empty tool call. On windows >= 32768 the
# floor equals ``window // 4`` and never binds.
_MIN_OUTPUT_TOKENS = 8192

# Fixed slack between the compaction input budget and the served window,
# absorbing client-vs-server chat-template token skew so a one-token
# undercount never trips a server-side length 400.
_WINDOW_MARGIN_TOKENS = 1024

# The reasoner cannot operate below this input budget (case f).
_MIN_INPUT_BUDGET = 8000


class EndpointDiscoveryError(RuntimeError):
    """An endpoint fact could not be discovered, or diverged from the
    declared/derived expectation. Raised at process start; uncaught it
    exits the process in seconds, naming the URL and what was seen."""


@dataclass(frozen=True)
class EndpointOverride:
    """Explicit model pin for offline/replay or an endpoint that reports no window.

    Canonical env form: ``SEARCH_ENDPOINT_SPEC_OVERRIDE=<model_id>:<max_model_len>``
    (parsed by :func:`parse_override`)."""

    model_id: str
    max_model_len: int


def parse_override(raw: str) -> EndpointOverride:
    """Parse the ``<model_id>:<max_model_len>`` override env format."""
    text = (raw or "").strip()
    model_id, sep, window = text.rpartition(":")
    if not sep or not model_id.strip() or not window.strip().isdigit():
        raise EndpointDiscoveryError(
            f"SEARCH_ENDPOINT_SPEC_OVERRIDE={raw!r} is malformed; expected "
            f"'<model_id>:<max_model_len>' (e.g. 'inkling-small:262144')"
        )
    return EndpointOverride(
        model_id=model_id.strip(), max_model_len=int(window.strip())
    )


@dataclass(frozen=True)
class EndpointSpec:
    """The discovered endpoint facts, frozen for the process lifetime.

    ``base_url`` is THE OpenAI root discovery probed, always ending in
    ``/v1`` (:func:`_openai_root`) — one URL; the engine load-balances its
    own replicas behind it, and every chat call posts under it. Service URLs may be comma-lists of replicas; they are
    frozen verbatim as probed."""

    base_url: str
    model_id: str
    max_model_len: int
    tokenizer_name: str
    output_reserve: int
    # The sha256 of the tokenizer.json the tokenizer loaded from: the
    # tokenizer's identity, wherever a host keeps it.
    tokenizer_sha256: str | None = None
    sam_url: str = ""
    # The model every SAM replica's ``/health`` names ("" when none names one).
    sam_model_id: str = ""
    # Whether the endpoint reported its own ``max_model_len`` on
    # ``/v1/models``. That is the tell for a dedicated engine we
    # launched: a self-hosted serve (SGLang) declares its window, while a hosted
    # multi-tenant endpoint does not (which is the whole reason
    # ``SEARCH_ENDPOINT_SPEC_OVERRIDE`` exists). Callers read it to
    # decide whether a first call pays engine cold-start cost worth
    # pre-paying. False on an offline run: nothing was probed.
    server_declared_window: bool = True

    @property
    def input_budget(self) -> int:
        """Compaction ceiling: prompt tokens must fit under this so that
        ``prompt + max_output_tokens`` can never exceed the served window.

        Subtracts ``max_output_tokens``, which is what the request actually
        pins, NOT ``output_reserve``. The two differ below a 32,768 window,
        where the ``_MIN_OUTPUT_TOKENS`` floor exceeds ``maxlen // 4`` -- and
        there a budget taken off ``output_reserve`` hands compaction a ceiling
        the server rejects, so a transcript compacted exactly to budget 400s
        on length: at 24,576, budget 17,408 plus a pinned 8,192 is 25,600
        against a 24,576 window.

        A no-op wherever the reserve already clears the floor, which is every
        window at or above 32,768.
        """
        return (self.max_model_len - self.max_output_tokens
                - _WINDOW_MARGIN_TOKENS)

    @property
    def max_output_tokens(self) -> int:
        """The request ``max_tokens`` pin: the output reserve, floored at a
        known thinking-completion size (see ``_MIN_OUTPUT_TOKENS``)."""
        return max(self.output_reserve, _MIN_OUTPUT_TOKENS)


def _output_reserve_for(max_model_len: int) -> int:
    return min(OUTPUT_RESERVE_CAP, max_model_len // 4)


# ---------------------------------------------------------------------------
# Probing
# ---------------------------------------------------------------------------


def _split_urls(raw: str | Sequence[str]) -> tuple[str, ...]:
    if isinstance(raw, str):
        parts = raw.split(",")
    else:
        parts = [p for chunk in raw for p in str(chunk).split(",")]
    return tuple(u.strip().rstrip("/") for u in parts if u.strip())


def _get_json(
    url: str,
    *,
    bearer: str | None = None,
    post: dict | None = None,
    timeout: float = _PROBE_TIMEOUT_S,
) -> object:
    """GET ``url`` (or POST the JSON ``post``) and parse the JSON body; raise
    EndpointDiscoveryError on transport failure, an HTTP error, or a non-JSON
    body. ``bearer`` rides an Authorization header — hosted
    OpenAI-compatible endpoints auth their /v1 routes, mirroring the chat
    path's bearer."""
    method = "GET" if post is None else "POST"
    try:
        req = urllib.request.Request(
            url, data=None if post is None else json.dumps(post).encode("utf-8"))
        if post is not None:
            req.add_header("Content-Type", "application/json")
        if bearer:
            req.add_header("Authorization", f"Bearer {bearer}")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read()
    except (urllib.error.URLError, OSError, ValueError, TimeoutError) as exc:
        raise EndpointDiscoveryError(
            f"endpoint unreachable: {method} {url} failed ({exc})"
        ) from exc
    try:
        return json.loads(body)
    except ValueError as exc:
        raise EndpointDiscoveryError(
            f"endpoint returned non-JSON: {method} {url} -> {body[:120]!r}"
        ) from exc


def _openai_root(url: str) -> str:
    """``url`` as the serve's OpenAI root, ending in ``/v1``.

    ``SEARCH_REASONER_URL`` may name the serve with or without that root;
    the model probe (``<root>/models``) and every chat call
    (``<root>/chat/completions``) hang off the one form returned here.
    """
    base = url.rstrip("/")
    return base if base.endswith("/v1") else f"{base}/v1"


def _models_url(base_url: str) -> str:
    return f"{base_url}/models"


def _probe_models(base_url: str) -> list[dict]:
    """``GET {base_url}/models`` -> the ``data`` model list (non-empty)."""
    payload = _get_json(
        _models_url(base_url),
        bearer=os.environ.get("LLM_API_KEY") or None,
    )
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list) or not data:
        raise EndpointDiscoveryError(
            f"{_models_url(base_url)} returned no served models "
            f"(data={data!r}) — the server is up but serves nothing"
        )
    return [m for m in data if isinstance(m, dict)]


def _facts_from_endpoint(
    base_url: str, override: EndpointOverride | None
) -> tuple[str, int, bool]:
    """One endpoint's (model_id, max_model_len, server_declared_window).

    The third element records whether the server stated its own window,
    which distinguishes a dedicated engine from a hosted endpoint — see
    :class:`EndpointSpec`.
    """
    models = _probe_models(base_url)
    ids = [str(m.get("id") or "") for m in models]
    if override is not None:
        # The override never bypasses the live check: the pinned id must be
        # among the served ids. A ``base:adapter`` pin (SGLang's OpenAI form
        # for routing a request through a served LoRA adapter — a BARE
        # adapter name in ``model`` silently serves the base) validates both
        # components; the window check reads the BASE entry, since adapter
        # entries carry ``max_model_len: null``.
        anchor_id = override.model_id
        if override.model_id not in ids:
            base, sep, adapter = override.model_id.partition(":")
            if not (sep and base in ids and adapter in ids):
                raise EndpointDiscoveryError(
                    f"SEARCH_ENDPOINT_SPEC_OVERRIDE names {override.model_id!r} "
                    f"but {_models_url(base_url)} serves {ids} — the pin does "
                    f"not match the live endpoint (a LoRA pin must be "
                    f"'<base>:<adapter>' with both ids served)"
                )
            anchor_id = base
        served = next(m for m in models if m.get("id") == anchor_id)
        served_len = served.get("max_model_len")
        if served_len and int(served_len) != override.max_model_len:
            raise EndpointDiscoveryError(
                f"SEARCH_ENDPOINT_SPEC_OVERRIDE pins max_model_len="
                f"{override.max_model_len} but {base_url} reports "
                f"{served_len} for {override.model_id!r}"
            )
        return override.model_id, override.max_model_len, bool(served_len)
    if len(models) != 1:
        raise EndpointDiscoveryError(
            f"{_models_url(base_url)} serves {len(models)} models ({ids}); "
            f"refusing to guess — set SEARCH_ENDPOINT_SPEC_OVERRIDE="
            f"'<model_id>:<max_model_len>' to pin one"
        )
    model = models[0]
    model_id = str(model.get("id") or "")
    max_model_len = model.get("max_model_len")
    if not model_id:
        raise EndpointDiscoveryError(
            f"{_models_url(base_url)} model entry has no id: {model!r}"
        )
    if not max_model_len:
        raise EndpointDiscoveryError(
            f"{_models_url(base_url)} reports no max_model_len for "
            f"{model_id!r} — cannot derive a token budget. If the endpoint "
            f"reports no window, set SEARCH_ENDPOINT_SPEC_OVERRIDE="
            f"'<model_id>:<max_model_len>'"
        )
    return model_id, int(max_model_len), True


# Per-service identity tokens: when a service's /health payload carries a
# ``service`` field, it must contain one of these substrings — a stale or
# foreign server answering 200 on the right port aborts instead of
# producing a silently-wrong green run. A payload without the field is
# reachability-checked only.
_SERVICE_IDENTITY_TOKENS: dict[str, tuple[str, ...]] = {
    "sam": ("sam",),
}


def _probe_service_health(name: str, urls: str) -> str:
    """Probe every replica of one service URL (comma-list tolerated) and
    return the ``model_id`` their ``/health`` names ("" when none does).
    Replicas naming different models are refused: one run, one model."""
    model_ids: dict[str, str] = {}
    for url in _split_urls(urls):
        try:
            payload = _get_json(f"{url}/health")
        except EndpointDiscoveryError as exc:
            raise EndpointDiscoveryError(
                f"service {name!r} failed its /health probe: {exc}"
            ) from exc
        payload = payload if isinstance(payload, dict) else {}
        identity = str(payload.get("service") or "").lower()
        expected = _SERVICE_IDENTITY_TOKENS.get(name, ())
        if identity and expected and not any(t in identity for t in expected):
            raise EndpointDiscoveryError(
                f"service {name!r} at {url} answered /health as "
                f"{identity!r} — a reachable-but-WRONG server; expected an "
                f"identity containing one of {expected}"
            )
        model_ids[url] = str(payload.get("model_id") or "")
    if len(set(model_ids.values())) > 1:
        raise EndpointDiscoveryError(
            f"service {name!r} replicas serve different models: {model_ids}"
        )
    return next(iter(model_ids.values()), "")


def _require_tokenizer(model_id: str) -> tuple[str, str | None]:
    """Resolve + load the tokenizer for ``model_id``: its name and the
    sha256 of the ``tokenizer.json`` it loaded.

    The tokenizer is a discovered fact: a served model whose tokenizer
    cannot load aborts at startup naming the unresolved repo, instead of
    the compactor silently skipping token estimation into an overflow.
    Lazy import keeps ``spec()``/``install_spec()`` readers free of the
    transformers import."""
    from worlds.llm.tokenizer import _hf_tokenizer_name, load_tokenizer, tokenizer_json_sha256

    tokenizer_name = _hf_tokenizer_name(model_id)
    if load_tokenizer(model_id) is None:
        raise EndpointDiscoveryError(
            f"tokenizer {tokenizer_name!r} for served model {model_id!r} "
            f"failed to load — the discovered window would be unmeasurable. "
            f"Set SEARCH_COMPACT_TOKENIZER_NAME to the HF repo or local directory that carries it."
        )
    return tokenizer_name, tokenizer_json_sha256(model_id)


# ---------------------------------------------------------------------------
# discover / install / read-back
# ---------------------------------------------------------------------------


def discover(
    base_url: str,
    service_urls: Mapping[str, str] | None = None,
    *,
    offline: bool = False,
    override: EndpointOverride | None = None,
) -> EndpointSpec:
    """Discover the endpoint facts, or raise :class:`EndpointDiscoveryError`.

    ``base_url``: THE reasoner endpoint — the compute profile's
    ``SEARCH_REASONER_URL``, the one legit human input, with or without
    its ``/v1`` root (the spec stores it with). Exactly one URL:
    multi-GPU throughput is the engine's own data parallelism behind this
    single endpoint (serve-wrapper ``SERVE_DP``), so a comma-list is
    refused loud instead of routed client-side.

    ``service_urls``: ``{"sam": url}``; empty
    values are skipped, every non-empty one must answer ``/health`` with a
    matching identity (comma-lists of replicas tolerated).

    ``offline=True`` skips all probes and REQUIRES ``override``.
    """
    url = str(base_url or "").strip().rstrip("/")
    if "," in url:
        raise EndpointDiscoveryError(
            f"SEARCH_REASONER_URL={base_url!r} is a comma-list — the "
            f"reasoner endpoint is ONE URL: the serving engine load-balances "
            f"its own data-parallel replicas behind it (SGLang --dp-size), "
            f"and no client-side endpoint picking exists"
        )
    if url:
        url = _openai_root(url)
    services = {k: str(v or "").strip() for k, v in (service_urls or {}).items()}
    sam_model_id = ""

    if offline:
        if override is None:
            raise EndpointDiscoveryError(
                "SEARCH_ENDPOINT_OFFLINE=1 but no explicit pin: an offline "
                "run cannot probe, so it must declare the endpoint it "
                "emulates via SEARCH_ENDPOINT_SPEC_OVERRIDE="
                "'<model_id>:<max_model_len>'"
            )
        # Nothing was probed, so nothing was declared.
        model_id, max_model_len = override.model_id, override.max_model_len
        server_declared_window = False
    else:
        if not url:
            raise EndpointDiscoveryError(
                "no reasoner endpoint to probe: SEARCH_REASONER_URL is empty"
            )
        model_id, max_model_len, server_declared_window = _facts_from_endpoint(
            url, override
        )
        if services.get("sam"):
            sam_model_id = _probe_service_health("sam", services["sam"])

    output_reserve = _output_reserve_for(max_model_len)
    tokenizer_name, tokenizer_sha256 = _require_tokenizer(model_id)

    spec = EndpointSpec(
        base_url=url,
        model_id=model_id,
        max_model_len=max_model_len,
        tokenizer_name=tokenizer_name,
        tokenizer_sha256=tokenizer_sha256,
        output_reserve=output_reserve,
        sam_url=services.get("sam", ""),
        sam_model_id=sam_model_id,
        server_declared_window=server_declared_window,
    )
    # Checked off the SPEC, never off a second spelling of the arithmetic: the
    # property's formula written twice would drift the moment one copy
    # changed. One source, so a fix cannot land in half the places that use
    # it.
    if spec.input_budget < _MIN_INPUT_BUDGET:
        raise EndpointDiscoveryError(
            f"served window max_model_len={max_model_len} leaves "
            f"input_budget={spec.input_budget} after max_output_tokens="
            f"{spec.max_output_tokens} + margin={_WINDOW_MARGIN_TOKENS} — "
            f"below the {_MIN_INPUT_BUDGET}-token reasoner minimum"
        )
    return spec


def discover_from_env() -> EndpointSpec:
    """The one canonical env -> :func:`discover` glue for process entry
    points (``benchmarks.citynav.run.cli``, ``benchmarks.flight``).

    Reads ``SEARCH_REASONER_URL`` + the service URL keys, honors the explicit
    ``SEARCH_ENDPOINT_OFFLINE`` / ``SEARCH_ENDPOINT_SPEC_OVERRIDE`` escape
    hatches."""

    override_raw = os.environ.get("SEARCH_ENDPOINT_SPEC_OVERRIDE", "").strip()
    return discover(
        os.environ.get("SEARCH_REASONER_URL", "http://127.0.0.1:8001/v1"),
        {"sam": os.environ.get("SAM_SERVER_URL", "")},
        offline=os.environ.get("SEARCH_ENDPOINT_OFFLINE", "").strip() == "1",
        override=parse_override(override_raw) if override_raw else None,
    )


def export_wire_env(spec: EndpointSpec) -> None:
    """Publish the DISCOVERED wire facts to the env the transport reads.

    The two sites serve one set of weights under different names, so the
    served id is a measurement, not a declaration: it comes off
    ``/v1/models``, and the config's ``llm_model`` is a card label. This is
    the one place the measurement becomes the id every LLM call sends.

    Ambient ``LLM_MODEL`` still wins: an operator pinning a wire id by hand is
    naming a served alias the probe would otherwise overwrite.
    """
    os.environ["LLM_BASE_URL"] = spec.base_url
    os.environ.setdefault("LLM_MODEL", spec.model_id)


#: Discovery's one structured request: a question a model answers after a
#: short thought, held to a strict schema as Interpret, Ask, the Examiner's
#: verdict and the Judge hold theirs.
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


def probe_reasoning(base_url: str, model_id: str) -> None:
    """Refuse a serve whose strict ``json_schema`` answer carries no reasoning.

    Sends :data:`_REASONING_PROBE` once, as the run's structured calls are
    sent: thinking on, at the run's reasoning effort, no ``max_tokens``. A
    serve that lets the model reason before the schema's grammar applies
    (SGLang 0.5.18 with ``--reasoning-parser inkling``) returns the thought
    in ``message.reasoning_content``. A serve whose grammar applies from the
    first token returns none, and would run Interpret, Ask, the Examiner's
    verdict and the Judge without thinking. ``usage.reasoning_tokens`` cannot
    tell the two apart: SGLang counts every token up to the first
    end-of-message, whatever the block held.
    """
    from worlds.llm.http import reasoner_timeout_s
    from worlds.llm.sampling import thinking_sampling_kwargs

    sampling = thinking_sampling_kwargs(temperature=1.0)
    url = f"{base_url}/chat/completions"
    reply = _get_json(
        url,
        bearer=os.environ.get("LLM_API_KEY") or None,
        post={"model": model_id, **_REASONING_PROBE, **sampling},
        timeout=reasoner_timeout_s(),
    )
    choices = reply.get("choices") if isinstance(reply, dict) else None
    message = (choices[0] or {}).get("message") if choices else None
    message = message if isinstance(message, dict) else {}
    reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
    if not str(reasoning).strip():
        raise EndpointDiscoveryError(
            f"POST {url} (model {model_id!r}) answered a strict json_schema "
            f"request at reasoning_effort={sampling['reasoning_effort']} with an "
            f"empty message.reasoning_content: this serve applies the schema's "
            f"grammar from the first token, so Interpret, Ask, the Examiner's "
            f"verdict and the Judge would answer without reasoning. Serve with "
            f"a reasoning parser that lets the model think first (SGLang 0.5.18: "
            f"--reasoning-parser inkling)"
        )


def discover_and_install() -> EndpointSpec:
    """Discover, probe, install, and publish: what every process entry point
    calls.

    One probe per process, at startup, before the first episode -- so an
    unreachable serve, an unloadable tokenizer or a serve whose structured
    answers carry no reasoning (:func:`probe_reasoning`, skipped offline)
    aborts the run with the endpoint named, instead of surfacing minutes
    later from inside an episode.
    """
    found = discover_from_env()
    if os.environ.get("SEARCH_ENDPOINT_OFFLINE", "").strip() != "1":
        probe_reasoning(found.base_url, os.environ.get("LLM_MODEL") or found.model_id)
    installed = install_spec(found)
    export_wire_env(installed)
    return installed


_SPEC: EndpointSpec | None = None
_SPEC_LOCK = threading.Lock()


def install_spec(new_spec: EndpointSpec) -> EndpointSpec:
    """Install the process-wide spec, exactly once.

    A second install with identical fields is a no-op (idempotent entry
    points); a second install with DIFFERENT fields raises — two divergent
    reads physically cannot coexist in one process."""
    global _SPEC
    with _SPEC_LOCK:
        if _SPEC is None:
            _SPEC = new_spec
            log.info(
                "endpoint spec installed: model_id=%s max_model_len=%d "
                "input_budget=%d max_output_tokens=%d base_url=%s",
                new_spec.model_id,
                new_spec.max_model_len,
                new_spec.input_budget,
                new_spec.max_output_tokens,
                new_spec.base_url,
            )
        elif _SPEC != new_spec:
            raise EndpointDiscoveryError(
                f"divergent second install_spec: installed={_SPEC} "
                f"new={new_spec}"
            )
        return _SPEC


def spec() -> EndpointSpec:
    """The installed spec. Raises when no install happened — a forgotten
    ``install_spec(discover_from_env())`` at the process entry point fails
    loud instead of silently defaulting to some model."""
    if _SPEC is None:
        raise EndpointDiscoveryError(
            "no EndpointSpec installed: the process entry point must run "
            "install_spec(discover_from_env()) before any consumer reads "
            "spec()"
        )
    return _SPEC


def spec_installed() -> bool:
    """Whether an install happened — for surfaces that legitimately run
    LLM-free (``--no-llm``) and record the served model as absent."""
    return _SPEC is not None
