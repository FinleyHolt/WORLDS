"""OpenAI-compatible chat-completions client.

A thin HTTP client over the ``/chat/completions`` endpoint, preserving the
``extra_body`` nesting OpenAI-compatible servers (the paper's SGLang) expect. The
reasoner, Examiner, and Judge all reach the model through this one call.

The response is wrapped in light ``_Raw*`` objects so callers can use the
familiar ``resp.choices[0].message.{content,reasoning,tool_calls}`` accessors
without depending on the OpenAI SDK.

Every call also leaves its exact I/O under the episode's workdir:
``<workdir>/flight/llm/transcript.jsonl`` takes one ``request`` record before
the POST and one ``response`` record after it, with the conversation stored
once (per-thread message deltas, params deduplicated by sha, image parts as
sha refs), and every request reconstructs exactly from that stream;
``SEARCH_COMPILE_WORKDIR`` names the workdir and nothing switches the
recording off. The workdir is read once, when the call starts, and the
transcript and the cost both land there, however late the answer comes.
"""

from __future__ import annotations

import base64
import binascii
import functools
import hashlib
import json
import logging
import os
import socket
import ssl
import threading
import time
import uuid
from pathlib import Path

import httpx

log = logging.getLogger(__name__)


class CallCancelled(Exception):
    """Raised when an in-flight call is cancelled by the caller."""


# Caller-supplied attribution tags. They never go on the wire: the transport
# pops them off the request kwargs and mirrors them into the flight log,
# where they key each transcript thread (a reasoner by its index, the
# examiner, the judge, the compactor).
_TRANSPORT_META_KEYS = (
    "transport_kind",
    "transport_subagent_id",
)


# ---------------------------------------------------------------------------
# Flight log
# ---------------------------------------------------------------------------


def _request_workdir() -> str:
    """The workdir a call belongs to, read once as the call starts.

    The variable is process-global and a worker flies its episodes one after
    another, so a call still out when the next episode starts would read the
    next episode's workdir at its end. The call binds this value at its start
    and carries it to its transcript and its cost.
    """
    return os.environ.get("SEARCH_COMPILE_WORKDIR", "").strip()


def _resolved_flight_log_dir(workdir: str) -> Path | None:
    """Where this mission's flight log goes: ``<workdir>/flight/llm``.

    Every chat-completions round-trip is mirrored into ``transcript.jsonl``
    there, an append-only record stream that stores the conversation ONCE
    (per-call message deltas + params dedup + image parts as sha refs)
    instead of a full re-serialization per call.

    Recording is not optional and no environment variable turns it off. A
    run that records nothing looks exactly like a run with nothing to say,
    so the only thing configurable is WHERE a mission writes, and that has
    one name already: ``SEARCH_COMPILE_WORKDIR``, which every runner that
    flies an episode sets.

    No workdir means no mission, a bare transport in a unit test rather
    than a flight, so there is nothing to record and nowhere to put it. That
    case says so at warning rather than passing silently, because "no
    mission is running" and "a mission is running unrecorded" are the two
    readings of an empty transcript and only one of them is fine.
    """
    if not workdir:
        global _WARNED_NO_WORKDIR
        if not _WARNED_NO_WORKDIR:
            _WARNED_NO_WORKDIR = True
            log.warning(
                "SEARCH_COMPILE_WORKDIR is unset: this process is making LLM "
                "calls that NOTHING is recording. Expected for a unit test; "
                "a flying mission sets it and gets flight/llm/transcript.jsonl."
            )
        return None
    return Path(workdir).expanduser() / "flight" / "llm"


# Said once per process. A per-call warning would bury the run's own log
# under one line per turn, which is how a real warning stops being read.
_WARNED_NO_WORKDIR = False

# The transcript is a SINGLE-PROCESS append stream: the Reasoners run as
# threads of the runner process, so one module lock serializes lines. A
# second process appending to the same file would interleave records
# undetected; one episode's workdir belongs to one process.
_FLIGHT_LOCK = threading.Lock()
# (flight_dir, transport quadruple) -> the previous request's scrubbed-message
# digests, for write-time delta encoding. Keyed by dir so sequential episodes
# in one process cannot cross-contaminate.
_FLIGHT_THREAD_DIGESTS: dict[tuple, list[str]] = {}
# flight_dir -> params shas already written to that transcript.
_FLIGHT_PARAMS_SEEN: dict[str, set[str]] = {}


def _scrub_image_parts(messages: list) -> list:
    """Message list with every data-URL image part replaced by a sha ref.

    ``{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,…"}}``
    becomes ``{"type": "image_ref", "media_type", "sha256", "bytes"}``. The
    sha is of the DECODED bytes, so a transcript image part names the exact
    jpeg the Examiner was handed. Non-data URLs pass through. Never mutates
    the input: the HTTP body sees the original."""
    out: list = []
    for msg in messages:
        content = msg.get("content") if isinstance(msg, dict) else None
        if not isinstance(content, list):
            out.append(msg)
            continue
        parts: list = []
        changed = False
        for part in content:
            url = (
                part.get("image_url", {}).get("url", "")
                if isinstance(part, dict) and part.get("type") == "image_url"
                else ""
            )
            if not (isinstance(url, str) and url.startswith("data:")):
                parts.append(part)
                continue
            head, _, b64 = url.partition(",")
            media_type = head[len("data:"):].split(";")[0] or "image/jpeg"
            try:
                raw = base64.b64decode(b64)
            except (ValueError, binascii.Error):
                raw = b64.encode("utf-8")  # undecodable: fingerprint as-is
            parts.append({
                "type": "image_ref",
                "media_type": media_type,
                "sha256": hashlib.sha256(raw).hexdigest(),
                "bytes": len(raw),
            })
            changed = True
        out.append({**msg, "content": parts} if changed else msg)
    return out


def _append_flight_record(directory: Path, record: dict) -> None:
    """Append one record line to ``<directory>/transcript.jsonl``.

    Filesystem errors are logged at warning and swallowed: flight-log writes
    must never fail an LLM call. The flush makes each line visible to a
    reader immediately."""
    try:
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "transcript.jsonl").open(
            "a", encoding="utf-8"
        ) as fh:
            fh.write(json.dumps(record, default=str) + "\n")
            fh.flush()
    except OSError as exc:
        log.warning("flight log write failed at %s: %s", directory, exc)


def _flight_request_record(
    directory: Path,
    request_id: str,
    body: dict,
    transport_meta: dict | None,
) -> None:
    """Append the params (if new) + request records for one dispatch.

    The flight log's "pending" pre-write: a reader sees the round the
    moment the call fires, before the response lands. ``new_messages`` is
    the delta against the same thread's previous call (write-time LCP over
    scrubbed-message digests); the reader reconstructs the full request as
    ``history[:n_prefix] + new_messages``, exactly. ``params`` (the body
    minus messages and stream flags: tools, response_format, sampling) is
    written once per distinct sha, which removes the other per-call
    re-serialization."""
    with _FLIGHT_LOCK:
        try:
            meta = {
                "kind": str(transport_meta.get("transport_kind") or "")
                if transport_meta else "",
                "subagent_id": (transport_meta or {}).get(
                    "transport_subagent_id"),
            }
            params = {
                k: v for k, v in body.items()
                if k not in ("messages", "stream", "stream_options")
            }
            params_sha = hashlib.sha256(
                json.dumps(params, sort_keys=True, default=str).encode("utf-8")
            ).hexdigest()[:16]
            seen = _FLIGHT_PARAMS_SEEN.setdefault(str(directory), set())
            if params_sha not in seen:
                _append_flight_record(
                    directory,
                    {"kind": "params", "sha": params_sha, "params": params},
                )
                seen.add(params_sha)

            scrubbed = _scrub_image_parts(body.get("messages") or [])
            digests = [
                hashlib.sha256(
                    json.dumps(m, sort_keys=True, default=str).encode("utf-8")
                ).hexdigest()[:16]
                for m in scrubbed
            ]
            thread_key = (str(directory), meta["kind"], meta["subagent_id"])
            prev = _FLIGHT_THREAD_DIGESTS.get(thread_key) or []
            n_prefix = 0
            for a, b in zip(prev, digests):
                if a != b:
                    break
                n_prefix += 1
            _FLIGHT_THREAD_DIGESTS[thread_key] = digests
            _append_flight_record(directory, {
                "kind": "request",
                "request_id": request_id,
                "created_at": time.time(),
                "transport": {k: v for k, v in meta.items() if v is not None},
                "params_sha": params_sha,
                "n_prefix": n_prefix,
                "n_messages": len(scrubbed),
                "new_messages": scrubbed[n_prefix:],
            })
        except Exception as exc:  # never fail the LLM call
            log.warning("flight request record failed at %s: %s",
                        directory, exc)


def _flight_response_record(
    directory: Path,
    request_id: str,
    response_json: dict,
) -> None:
    """Append the response record that closes one request_id."""
    with _FLIGHT_LOCK:
        _append_flight_record(directory, {
            "kind": "response",
            "request_id": request_id,
            "ts": time.time(),
            "response": response_json,
        })


class _RawFn:
    __slots__ = ("name", "arguments")

    def __init__(self, d: dict):
        self.name = d.get("name", "")
        self.arguments = d.get("arguments", "")


class _RawToolCall:
    __slots__ = ("id", "type", "function")

    def __init__(self, d: dict):
        self.id = d.get("id")
        self.type = d.get("type", "function")
        self.function = _RawFn(d.get("function", {}))


class _RawChoiceMessage:
    """Minimal stand-in for an OpenAI ChatCompletionMessage."""

    __slots__ = ("content", "tool_calls", "reasoning")

    def __init__(self, d: dict):
        self.content = d.get("content")
        # Serves name the reasoning channel ``reasoning`` or
        # ``reasoning_content``. Read the first, fall back to the second.
        self.reasoning = d.get("reasoning") or d.get("reasoning_content")
        self.tool_calls = [_RawToolCall(tc) for tc in (d.get("tool_calls") or [])]


class _RawChoice:
    __slots__ = ("message", "finish_reason")

    def __init__(self, d: dict):
        self.message = _RawChoiceMessage(d.get("message", {}))
        self.finish_reason = d.get("finish_reason", "")


class _RawUsage:
    __slots__ = ("completion_tokens", "reasoning_tokens")

    def __init__(self, d: dict):
        self.completion_tokens = d.get("completion_tokens", 0)
        # The serve's own count, 0 where it reports none. SGLang counts every
        # token up to the first end-of-message, so a count does not show the
        # model reasoned; ``message.reasoning_content`` does.
        self.reasoning_tokens = d.get("reasoning_tokens", 0) or 0


class _RawResponse:
    __slots__ = ("choices", "usage")

    def __init__(self, d: dict):
        self.choices = [_RawChoice(c) for c in d.get("choices", [])]
        self.usage = _RawUsage(d.get("usage", {}) or {})



#: The per-call read timeout a reasoning call waits for its answer.
REASONER_TIMEOUT_DEFAULT_S = 1800.0

#: How often an in-flight call's watch looks at its cancel event.
_CANCEL_POLL_S = 0.25


class _CancelWatch:
    """Aborts one in-flight request the moment its cancel event is set.

    The request runs on a blocking socket, and closing a client from another
    thread does not wake a blocked read. The watch takes the socket off the
    transport's ``trace`` extension as it connects and shuts it down on
    cancel: the read returns at once and the serve sees the connection drop
    and frees the slot.
    """

    def __init__(self, cancel_event: threading.Event) -> None:
        self._cancel = cancel_event
        self._done = threading.Event()
        self._lock = threading.Lock()
        self._sockets: list[socket.socket] = []
        self._aborted = False
        threading.Thread(target=self._watch, name="llm-cancel-watch", daemon=True).start()

    def trace(self, name: str, info: dict) -> None:
        if name not in ("connection.connect_tcp.complete", "connection.start_tls.complete"):
            return
        stream = info.get("return_value")
        sock = stream.get_extra_info("socket") if stream is not None else None
        if sock is None:
            return
        with self._lock:
            self._sockets.append(sock)
            if self._aborted:
                _shutdown(sock)

    def _watch(self) -> None:
        while not self._done.is_set():
            if self._cancel.wait(_CANCEL_POLL_S):
                with self._lock:
                    self._aborted = True
                    for sock in self._sockets:
                        _shutdown(sock)
                return

    def close(self) -> None:
        self._done.set()


def _shutdown(sock: socket.socket) -> None:
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass  # already closed


def reasoner_timeout_s() -> float:
    """Per-call transport timeout of a Reasoner's calls, from
    ``SEARCH_REASONER_TIMEOUT_S`` (the Examiner's is the run config's
    ``examiner_timeout_s``).

    Unset or blank takes the default, 1800 s. A timeout shorter than the
    serve's queue under a full run feeds the queue: the retry that follows a
    timed-out attempt re-sends the call and resamples it while the serve
    still works on the first. A call that times out on all three of its
    attempts still ends inside the stage deadlines (the races' 14,400 s, the
    stop round's 10,800 s). Anything set must be a positive number; a
    malformed or zero value raises, because httpx reads 0 as "time out
    immediately", never "no limit".
    """
    raw = os.environ.get("SEARCH_REASONER_TIMEOUT_S", "").strip()
    if not raw:
        return REASONER_TIMEOUT_DEFAULT_S
    value = float(raw)
    if value <= 0:
        raise ValueError(f"SEARCH_REASONER_TIMEOUT_S={raw!r} is not a positive number of seconds")
    return value

#: HTTP statuses below 500 that are the serve's weather rather than a request
#: built wrong: a request timeout and a rate limit. The transport retries
#: them like a 5xx, and ``worlds.search.reasoning.errors`` classes them as
#: infrastructure; any other 4xx is the request's own fault.
TRANSIENT_CLIENT_STATUSES = (408, 429)

#: Retries of a failed call, and the first backoff: the backoff doubles from
#: it, so the default schedule waits 1, 2, 4, 8, 16 and 32 s (63 s over seven
#: attempts), long enough to ride out a serve restart.
_MAX_RETRIES = 6
_BACKOFF_BASE_S = 1.0
#: A timed-out attempt already waited its whole ``timeout``: it is retried at
#: most this many times, inside the same schedule.
_TIMEOUT_RETRIES = 2


@functools.cache
def _tls_context() -> ssl.SSLContext:
    """httpx's default verification context (its CA bundle, with
    ``SSL_CERT_FILE``/``SSL_CERT_DIR`` honoured), built at the first call and
    handed to every client after: loading the bundle costs about 40 ms of CPU,
    which every attempt of every call would otherwise pay."""
    return httpx.create_ssl_context()


def _back_off(delay_s: float, cancel_event: threading.Event | None) -> None:
    """Wait ``delay_s`` before a retry, waking at once if the call is cancelled."""
    if cancel_event is None:
        time.sleep(delay_s)
    else:
        cancel_event.wait(delay_s)


def chat_completions_raw(
    base_url: str,
    api_key: str | None,
    *,
    timeout: float = 14400.0,
    max_retries: int = _MAX_RETRIES,
    backoff_s: float = _BACKOFF_BASE_S,
    **kwargs,
) -> _RawResponse:
    """POST a chat completion through :func:`post_chat_completion`, recorded
    and booked to the workdir the call starts in.

    ``extra_body`` nesting is preserved as-is. The long timeout only kills a
    truly hung call; the pipeline's stage deadlines are the real ceiling.

    Under a workdir the call leaves its request record in the flight log
    before the POST and its response record after; a call that fails stays
    a pending round there, which is what it was. The answer's ``usage`` is
    booked to the workdir (:func:`episode_usage`), as are the attempts
    :func:`post_chat_completion` counts.
    """
    transport_meta = {k: kwargs.pop(k, None) for k in _TRANSPORT_META_KEYS}
    cancel_event: threading.Event | None = kwargs.pop("cancel_event", None)
    body = {k: v for k, v in kwargs.items() if v is not None}

    workdir = _request_workdir()
    flight_dir = _resolved_flight_log_dir(workdir)
    request_id = uuid.uuid4().hex
    if flight_dir is not None:
        _flight_request_record(flight_dir, request_id, body, transport_meta)

    response_json = post_chat_completion(
        base_url, api_key, body, timeout=timeout, max_retries=max_retries,
        backoff_s=backoff_s, cancel_event=cancel_event, workdir=workdir,
    )
    if flight_dir is not None:
        _flight_response_record(flight_dir, request_id, response_json)
    _account_usage(response_json, workdir)
    return _RawResponse(response_json)


def post_chat_completion(
    base_url: str,
    api_key: str | None,
    body: dict,
    *,
    timeout: float,
    max_retries: int = _MAX_RETRIES,
    backoff_s: float = _BACKOFF_BASE_S,
    cancel_event: threading.Event | None = None,
    workdir: str | None = None,
) -> dict:
    """POST ``body`` to ``<base_url>/chat/completions`` and return the reply's
    JSON, retrying what a serve restart looks like.

    Retried: a connect or transport error, a 5xx, a 408 or a 429. The
    backoff before retry ``k`` is ``backoff_s * 2**k``: by default 1, 2, 4,
    8, 16 and 32 s, seven attempts over 63 s of backoff. A timed-out attempt
    is retried at most ``_TIMEOUT_RETRIES`` times, since each one already
    waited ``timeout``. Any other 4xx surfaces at once with a concise
    diagnostic logged: a malformed request retrying would not fix. The last
    failure raises its ``httpx.HTTPError``.

    A ``cancel_event`` set while the call is out, or while it backs off,
    aborts it and raises :class:`CallCancelled`; its result is never handed
    back. Under ``workdir`` the episode's usage counts it under
    ``cancelled``, and every attempt that times out under ``timed_out``:
    neither reports tokens, and the row says how many requests it could not
    price. It also counts the serve's weather: every attempt retried on a
    transport error or a retried status (``transport_retries``) and every
    call that raised one after its retries (``transport_failures``).
    ``workdir=None`` (discovery's reasoning probe, which belongs to no
    episode) counts nothing.
    """
    def count(outcome: str) -> None:
        if workdir is not None:
            _count(workdir, outcome)

    # One endpoint: discovery refuses a comma-list, and the serve balances
    # its own replicas behind it.
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    timed_out = 0
    for attempt in range(max_retries + 1):
        if cancel_event is not None and cancel_event.is_set():
            count("cancelled")
            raise CallCancelled(f"cancelled before attempt {attempt + 1}")
        delay_s = backoff_s * (2**attempt)
        watch = _CancelWatch(cancel_event) if cancel_event is not None else None
        try:
            with httpx.Client(timeout=timeout, verify=_tls_context()) as client:
                r = client.post(
                    url, headers=headers, json=body,
                    extensions={"trace": watch.trace} if watch is not None else None,
                )
            if cancel_event is not None and cancel_event.is_set():
                # The answer landed as the caller gave up on it: never used.
                count("cancelled")
                raise CallCancelled("cancelled as the answer landed")
            transient = r.status_code >= 500 or r.status_code in TRANSIENT_CLIENT_STATUSES
            if transient and attempt < max_retries:
                count("transport_retries")
                log.warning(
                    "LLM %d on attempt %d/%d; retrying in %.1fs",
                    r.status_code, attempt + 1, max_retries + 1, delay_s,
                )
                _back_off(delay_s, cancel_event)
                continue
            r.raise_for_status()
            return r.json()
        except (httpx.RequestError, httpx.HTTPStatusError) as e:
            if cancel_event is not None and cancel_event.is_set():
                count("cancelled")
                raise CallCancelled("cancelled in flight") from e
            if isinstance(e, httpx.TimeoutException):
                count("timed_out")
                timed_out += 1
            if (
                isinstance(e, httpx.HTTPStatusError)
                and e.response.status_code < 500
                and e.response.status_code not in TRANSIENT_CLIENT_STATUSES
            ):
                try:
                    detail = e.response.text[:1000]
                except (httpx.ResponseNotRead, UnicodeDecodeError):
                    detail = "<unreadable response body>"
                log.error(
                    "LLM %d (model=%r, n_messages=%d): %s",
                    e.response.status_code,
                    body.get("model"),
                    len(body.get("messages") or []),
                    detail,
                )
                raise  # the request's own fault; retrying won't help
            if attempt >= max_retries or timed_out > _TIMEOUT_RETRIES:
                count("transport_failures")
                raise
            count("transport_retries")
            log.warning(
                "LLM transport error on attempt %d/%d: %s; retrying in %.1fs",
                attempt + 1, max_retries + 1, e, delay_s,
            )
            _back_off(delay_s, cancel_event)
        finally:
            if watch is not None:
                watch.close()
    raise AssertionError("unreachable: the last attempt returns or raises")


# --- per-episode token accounting -------------------------------------------
# Every request's ``usage`` is summed under the workdir the request started in
# (``SEARCH_COMPILE_WORKDIR``, set per episode by the runner, bound at the
# call's start) so a row can carry what the episode spent. The paper's cost
# numbers came from a request log the release tree does not keep; this is the
# one place every reasoner, Examiner, Judge, and compaction call passes
# through. ``requests`` counts the answers that reported usage;
# ``cached_tokens`` sums the prompt tokens the serve read from its prefix cache
# (``usage.prompt_tokens_details.cached_tokens``, 0 where it reports none);
# ``cancelled`` and ``timed_out`` count the requests that reported none;
# ``transport_retries`` counts the attempts retried on the serve's weather and
# ``transport_failures`` the calls that raised it after their retries.
_USAGE_LOCK = threading.Lock()
_USAGE: dict[str, dict[str, int]] = {}
_NO_USAGE = {
    "requests": 0, "prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0,
    "cancelled": 0, "timed_out": 0, "transport_retries": 0, "transport_failures": 0,
}


def _account_usage(body: object, workdir: str) -> None:
    if not isinstance(body, dict):
        return
    u = body.get("usage")
    if not isinstance(u, dict) or not u:
        return
    details = u.get("prompt_tokens_details")
    cached = details.get("cached_tokens") if isinstance(details, dict) else 0
    with _USAGE_LOCK:
        d = _USAGE.setdefault(workdir, dict(_NO_USAGE))
        d["requests"] += 1
        d["prompt_tokens"] += int(u.get("prompt_tokens") or 0)
        d["cached_tokens"] += int(cached or 0)
        d["completion_tokens"] += int(u.get("completion_tokens") or 0)


def _count(workdir: str, outcome: str) -> None:
    """Count one outcome under ``workdir``: a request that reported no usage
    (``cancelled``, ``timed_out``), or the serve's weather
    (``transport_retries``, ``transport_failures``)."""
    with _USAGE_LOCK:
        _USAGE.setdefault(workdir, dict(_NO_USAGE))[outcome] += 1


def episode_usage(workdir: str | None = None, *, clear: bool = False) -> dict[str, int]:
    """The tokens spent under ``workdir`` so far (defaults to the current one).

    ``clear`` ends the episode's accounting: its usage, and its flight log's
    write-time bookkeeping (each thread's last digests, the params written)."""
    key = workdir if workdir is not None else _request_workdir()
    with _USAGE_LOCK:
        d = dict(_USAGE.get(key) or _NO_USAGE)
        if clear:
            _USAGE.pop(key, None)
    if clear and key:
        directory = str(Path(key).expanduser() / "flight" / "llm")
        with _FLIGHT_LOCK:
            _FLIGHT_PARAMS_SEEN.pop(directory, None)
            for thread in [t for t in _FLIGHT_THREAD_DIGESTS if t[0] == directory]:
                del _FLIGHT_THREAD_DIGESTS[thread]
    return d
