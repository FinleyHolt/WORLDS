"""OpenAI-compatible chat-completions client, without the OpenAI SDK.

The Reasoners, Examiner, Judge and compactor all reach the model through
:func:`chat_completions_raw`. Every call is recorded under the episode's
workdir (``SEARCH_COMPILE_WORKDIR``, read once as the call starts):
``<workdir>/flight/llm/transcript.jsonl`` takes a ``request`` record before
the POST and a ``response`` record after, storing the conversation once
(per-thread message deltas, params deduplicated by sha, images as sha refs)
so every request reconstructs exactly. Token usage is booked to the same
workdir (:func:`episode_usage`).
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
from types import SimpleNamespace

import httpx

log = logging.getLogger(__name__)


class CallCancelled(Exception):
    """Raised when an in-flight call is cancelled by the caller."""


# Caller attribution tags: popped off the request before it is sent, they key
# each transcript thread in the flight log.
_TRANSPORT_META_KEYS = (
    "transport_kind",
    "transport_subagent_id",
)


# ---------------------------------------------------------------------------
# Flight log
# ---------------------------------------------------------------------------


def _request_workdir() -> str:
    """The workdir a call belongs to, read once as the call starts so a late
    answer still lands in its own episode's transcript and cost."""
    return os.environ.get("SEARCH_COMPILE_WORKDIR", "").strip()


def _resolved_flight_log_dir(workdir: str) -> Path | None:
    """Where this mission's flight log goes: ``<workdir>/flight/llm``.

    No workdir (a bare transport in a unit test) records nothing, and warns
    once per process so an unrecorded mission cannot pass silently.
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


_WARNED_NO_WORKDIR = False

# The transcript is a single-process append stream (the Reasoners are threads);
# one episode's workdir belongs to one process.
_FLIGHT_LOCK = threading.Lock()
# (flight_dir, kind, subagent_id) -> the previous request's scrubbed-message
# digests, for write-time delta encoding.
_FLIGHT_THREAD_DIGESTS: dict[tuple, list[str]] = {}
# flight_dir -> params shas already written to that transcript.
_FLIGHT_PARAMS_SEEN: dict[str, set[str]] = {}


def _scrub_image_parts(messages: list) -> list:
    """A copy of ``messages`` with every data-URL image part replaced by
    ``{"type": "image_ref", "media_type", "sha256", "bytes"}``, the sha taken
    over the decoded bytes. The input is not mutated."""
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
    """Append one record line to ``<directory>/transcript.jsonl``; an
    ``OSError`` is logged, never raised into the LLM call."""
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
    """Append the params (once per sha) and request records for one dispatch,
    before the POST. The full request is ``history[:n_prefix] + new_messages``,
    ``history`` being the same thread's previous request."""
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


def _response_namespace(d: dict) -> SimpleNamespace:
    """The response as ``resp.choices[i].message.{content,reasoning,tool_calls}``
    and ``.finish_reason``; ``reasoning`` falls back to ``reasoning_content``."""

    def tool_call(tc: dict) -> SimpleNamespace:
        fn = tc.get("function", {})
        return SimpleNamespace(
            id=tc.get("id"),
            type=tc.get("type", "function"),
            function=SimpleNamespace(name=fn.get("name", ""), arguments=fn.get("arguments", "")),
        )

    def choice(c: dict) -> SimpleNamespace:
        m = c.get("message", {})
        message = SimpleNamespace(
            content=m.get("content"),
            reasoning=m.get("reasoning") or m.get("reasoning_content"),
            tool_calls=[tool_call(tc) for tc in (m.get("tool_calls") or [])],
        )
        return SimpleNamespace(message=message, finish_reason=c.get("finish_reason", ""))

    return SimpleNamespace(choices=[choice(c) for c in d.get("choices", [])])


#: The per-call read timeout a reasoning call waits for its answer.
REASONER_TIMEOUT_DEFAULT_S = 1800.0

#: How often an in-flight call's watch looks at its cancel event.
_CANCEL_POLL_S = 0.25


class _CancelWatch:
    """Aborts one in-flight request the moment its cancel event is set.

    Closing a client from another thread does not wake a blocked read, so the
    watch takes the socket off httpx's ``trace`` extension and shuts it down;
    the serve sees the drop and frees the slot.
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
    """Per-call timeout of a Reasoner, Judge, compaction-summary or probe call:
    ``SEARCH_REASONER_TIMEOUT_S``, default 1800 s (the Examiner's is the
    config's ``examiner_timeout_s``).

    A timeout shorter than the serve's queue feeds it (the retry resamples
    while the serve still works on the first). Three timed-out attempts at
    1800 s end inside the config's stage deadlines (14,400 s races, 10,800 s
    stop round). Raises unless ``0 < value <= threading.TIMEOUT_MAX``.
    """
    raw = os.environ.get("SEARCH_REASONER_TIMEOUT_S")
    if raw is None:
        return REASONER_TIMEOUT_DEFAULT_S
    try:
        value = float(raw.strip())
    except ValueError:
        value = 0.0
    if not 0 < value <= threading.TIMEOUT_MAX:  # zero, negative, NaN or unbounded
        raise ValueError(f"SEARCH_REASONER_TIMEOUT_S={raw!r} is not a positive number of seconds "
                         "at most threading.TIMEOUT_MAX")
    return value

#: 4xx statuses that are the serve's weather (timeout, rate limit): retried
#: like a 5xx and classed as infrastructure; any other 4xx is the request's fault.
TRANSIENT_CLIENT_STATUSES = (408, 429)

#: Retries and first backoff: waits 1, 2, 4, 8, 16, 32 s (63 s over seven
#: attempts), enough to ride out a serve restart.
_MAX_RETRIES = 6
_BACKOFF_BASE_S = 1.0
#: Timed-out attempts already waited ``timeout``, so at most this many retry.
_TIMEOUT_RETRIES = 2


@functools.cache
def _tls_context() -> ssl.SSLContext:
    """httpx's default verification context, built once (loading the CA
    bundle costs about 40 ms per client)."""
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
) -> SimpleNamespace:
    """POST a chat completion through :func:`post_chat_completion`, recorded
    in the flight log and booked to the workdir the call starts in (a failed
    call stays a pending request record).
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
    return _response_namespace(response_json)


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
    """POST ``body`` to ``<base_url>/chat/completions`` and return the reply's JSON.

    Retries a transport error, a 5xx, a 408 or a 429 with backoff
    ``backoff_s * 2**k`` (timeouts at most ``_TIMEOUT_RETRIES`` times); any
    other 4xx raises at once. A ``cancel_event`` set while the call is out or
    backing off raises :class:`CallCancelled`. Under ``workdir`` each outcome
    is counted (``cancelled``, ``timed_out``, ``transport_retries``,
    ``transport_failures``); ``workdir=None`` (the startup probe) counts nothing.
    """
    def count(outcome: str) -> None:
        if workdir is not None:
            _count(workdir, outcome)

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
# Every answer's ``usage`` is summed under the workdir its call started in.
# ``requests`` counts answers that reported usage; ``cached_tokens``
# (``usage.prompt_tokens_details.cached_tokens``) is absent when the serve
# sends no ``prompt_tokens_details``; ``cancelled`` and ``timed_out`` count
# requests that reported none; ``transport_retries`` counts retried attempts
# and ``transport_failures`` calls that raised after their retries.
_USAGE_LOCK = threading.Lock()
_USAGE: dict[str, dict[str, int]] = {}
_NO_USAGE = {
    "requests": 0, "prompt_tokens": 0, "completion_tokens": 0,
    "cancelled": 0, "timed_out": 0, "transport_retries": 0, "transport_failures": 0,
}


def _account_usage(body: object, workdir: str) -> None:
    if not isinstance(body, dict):
        return
    u = body.get("usage")
    if not isinstance(u, dict) or not u:
        return
    details = u.get("prompt_tokens_details")
    with _USAGE_LOCK:
        d = _USAGE.setdefault(workdir, dict(_NO_USAGE))
        d["requests"] += 1
        d["prompt_tokens"] += int(u.get("prompt_tokens") or 0)
        d["completion_tokens"] += int(u.get("completion_tokens") or 0)
        if isinstance(details, dict):
            d["cached_tokens"] = d.get("cached_tokens", 0) + int(details.get("cached_tokens") or 0)


def _count(workdir: str, outcome: str) -> None:
    """Count one outcome key of :data:`_NO_USAGE` under ``workdir``."""
    with _USAGE_LOCK:
        _USAGE.setdefault(workdir, dict(_NO_USAGE))[outcome] += 1


def episode_usage(workdir: str | None = None, *, clear: bool = False) -> dict[str, int]:
    """The tokens spent under ``workdir`` so far (defaults to the current one).

    ``clear`` also drops the episode's flight-log delta bookkeeping."""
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
