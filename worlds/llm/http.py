"""OpenAI-compatible chat-completions client.

A thin HTTP client over the ``/chat/completions`` endpoint, preserving the
``extra_body`` nesting vLLM and other OpenAI-compatible servers expect. The
reasoner, Examiner, and Judge all reach the model through this one call.

The response is wrapped in light ``_Raw*`` objects so callers can use the
familiar ``resp.choices[0].message.{content,reasoning,tool_calls}`` accessors
without depending on the OpenAI SDK.
"""

from __future__ import annotations

import logging
import random
import time

import httpx

log = logging.getLogger(__name__)


class CallCancelled(Exception):
    """Raised when an in-flight call is cancelled by the caller."""


# Caller-supplied attribution tags. They never go on the wire; we pop them off
# the request kwargs so any call site can pass them harmlessly.
_TRANSPORT_META_KEYS = (
    "transport_kind",
    "transport_subagent_id",
    "transport_clause_id",
    "transport_agent_idx",
)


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

    __slots__ = ("content", "tool_calls", "reasoning", "model_extra")

    def __init__(self, d: dict):
        self.content = d.get("content")
        # vLLM >=0.21 emits ``reasoning``; older builds and some backends emit
        # ``reasoning_content``. Read the new name first, fall back to the old.
        self.reasoning = d.get("reasoning") or d.get("reasoning_content")
        self.model_extra = d
        self.tool_calls = [_RawToolCall(tc) for tc in (d.get("tool_calls") or [])]


class _RawChoice:
    __slots__ = ("message", "finish_reason")

    def __init__(self, d: dict):
        self.message = _RawChoiceMessage(d.get("message", {}))
        self.finish_reason = d.get("finish_reason", "")


class _RawUsage:
    __slots__ = ("prompt_tokens", "completion_tokens", "total_tokens")

    def __init__(self, d: dict):
        self.prompt_tokens = d.get("prompt_tokens", 0)
        self.completion_tokens = d.get("completion_tokens", 0)
        self.total_tokens = d.get("total_tokens", 0)


class _RawResponse:
    __slots__ = ("choices", "usage")

    def __init__(self, d: dict):
        self.choices = [_RawChoice(c) for c in d.get("choices", [])]
        self.usage = _RawUsage(d.get("usage", {}) or {})


def pick_vllm_endpoint(base_url: str) -> str:
    """Resolve a possibly comma-separated base URL to ONE endpoint.

    A comma-list spreads the call stream across replicas; ``random.choice`` is
    fork-safe (no shared counter). A single URL is returned unchanged.
    """
    if "," not in base_url:
        return base_url
    urls = [u.strip() for u in base_url.split(",") if u.strip()]
    return random.choice(urls) if urls else base_url


def _chat_completions_raw(
    base_url: str,
    api_key: str | None,
    *,
    timeout: float = 14400.0,
    max_retries: int = 2,
    backoff_s: float = 1.5,
    **kwargs,
) -> _RawResponse:
    """POST a chat completion, retrying transient 5xx / connection errors.

    ``extra_body`` nesting is preserved as-is. 4xx responses surface
    immediately (a malformed request retrying would not fix), with a concise
    diagnostic logged. The long timeout only kills a truly hung call; the
    pipeline's stage deadlines are the real ceiling.
    """
    for k in _TRANSPORT_META_KEYS:
        kwargs.pop(k, None)
    kwargs.pop("cancel_event", None)
    body = {k: v for k, v in kwargs.items() if v is not None}

    url = pick_vllm_endpoint(base_url).rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            with httpx.Client(timeout=timeout) as client:
                r = client.post(url, headers=headers, json=body)
            if 500 <= r.status_code < 600 and attempt < max_retries:
                log.warning(
                    "LLM %d on attempt %d/%d; retrying in %.1fs",
                    r.status_code, attempt + 1, max_retries + 1,
                    backoff_s * (2**attempt),
                )
                time.sleep(backoff_s * (2**attempt))
                continue
            r.raise_for_status()
            return _RawResponse(r.json())
        except (httpx.RequestError, httpx.HTTPStatusError) as e:
            last_exc = e
            if isinstance(e, httpx.HTTPStatusError) and e.response.status_code < 500:
                try:
                    detail = e.response.text[:1000]
                except Exception:
                    detail = "<unreadable response body>"
                log.error(
                    "LLM %d (model=%r, n_messages=%d): %s",
                    e.response.status_code,
                    body.get("model"),
                    len(body.get("messages") or []),
                    detail,
                )
                raise  # a <500 is a request bug; retrying won't help
            if attempt >= max_retries:
                raise
            log.warning(
                "LLM transport error on attempt %d/%d: %s; retrying in %.1fs",
                attempt + 1, max_retries + 1, e, backoff_s * (2**attempt),
            )
            time.sleep(backoff_s * (2**attempt))
    assert last_exc is not None
    raise last_exc
