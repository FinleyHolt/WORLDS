"""A call rides out a serve restart; a request the serve refuses fails at once.

A connect or transport error, a 5xx, a 408 or a 429 is retried after 1, 2,
4, 8, 16 and 32 s: 63 s of backoff over seven attempts. A timed-out attempt
has already waited its whole timeout, so it is retried at most twice. Any
other 4xx is the request's own fault and is not retried. The backoff wakes
the moment the call is cancelled.
"""

from __future__ import annotations

import threading
import time

import httpx
import pytest

from worlds.llm import http as llm_http

RESPONSE = {
    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}


def _call(**kwargs):
    return llm_http.chat_completions_raw(
        "http://reasoner.invalid/v1", None, timeout=60.0, model="m",
        messages=[{"role": "user", "content": "a"}], **kwargs,
    )


def _serve(monkeypatch, replies):
    """Mock the serve: each request takes the next reply (an exception to
    raise, or a status to answer with); past the list, 200."""
    attempts = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(time.monotonic())
        reply = replies[len(attempts) - 1] if len(attempts) <= len(replies) else 200
        if isinstance(reply, Exception):
            raise reply
        return httpx.Response(reply, json=RESPONSE if reply == 200 else {"error": reply})

    real_client = httpx.Client
    monkeypatch.setattr(
        llm_http.httpx, "Client",
        lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw),
    )
    return attempts


@pytest.fixture
def delays(monkeypatch):
    waited: list[float] = []
    monkeypatch.setattr(llm_http, "_back_off", lambda delay_s, cancel_event: waited.append(delay_s))
    return waited


def test_a_serve_that_comes_back_within_the_window_answers(monkeypatch, delays):
    down = [httpx.ConnectError("Connection refused")] * 3 + [503, 502]
    attempts = _serve(monkeypatch, down)
    assert _call().choices[0].message.content == "ok"
    assert len(attempts) == 6 and delays == [1.0, 2.0, 4.0, 8.0, 16.0]


def test_a_serve_that_stays_down_fails_after_a_minute_of_backoff(monkeypatch, delays):
    attempts = _serve(monkeypatch, [httpx.ConnectError("Connection refused")] * 20)
    with pytest.raises(httpx.ConnectError):
        _call()
    assert len(attempts) == 7 and delays == [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
    assert 60.0 <= sum(delays) <= 90.0


@pytest.mark.parametrize("status", [408, 429])
def test_the_serves_own_client_statuses_are_retried(monkeypatch, delays, status):
    attempts = _serve(monkeypatch, [status, status])
    assert _call().choices[0].message.content == "ok"
    assert len(attempts) == 3 and delays == [1.0, 2.0]


@pytest.mark.parametrize("status", [400, 404, 413])
def test_a_refused_request_is_not_retried(monkeypatch, delays, status):
    attempts = _serve(monkeypatch, [status])
    with pytest.raises(httpx.HTTPStatusError):
        _call()
    assert len(attempts) == 1 and delays == []


def test_a_timed_out_attempt_is_retried_at_most_twice(monkeypatch, delays):
    attempts = _serve(monkeypatch, [httpx.ReadTimeout("read timed out")] * 20)
    with pytest.raises(httpx.ReadTimeout):
        _call()
    assert len(attempts) == 3 and delays == [1.0, 2.0]


class _BackoffWatched(threading.Event):
    """A cancel event that tells when a call backs off on it: the transport's
    own cancel watch polls it briefly, a backoff waits on it for its whole
    delay."""

    def __init__(self, backoff_s: float) -> None:
        super().__init__()
        self.backoff_s = backoff_s
        self.backing_off = threading.Event()

    def wait(self, timeout=None):
        if timeout is not None and timeout >= self.backoff_s:
            self.backing_off.set()
        return super().wait(timeout)


def test_the_backoff_wakes_when_the_call_is_cancelled(monkeypatch):
    """Cancelled while it sits out a minute of backoff after the serve
    refused it, the call wakes at once, before a second attempt."""
    attempts = _serve(monkeypatch, [httpx.ConnectError("Connection refused")] * 20)
    cancel = _BackoffWatched(60.0)
    threading.Thread(target=lambda: (cancel.backing_off.wait(30.0), cancel.set()), daemon=True).start()
    t0 = time.monotonic()
    with pytest.raises(llm_http.CallCancelled):
        _call(cancel_event=cancel, backoff_s=60.0)
    assert time.monotonic() - t0 < 30.0
    assert cancel.backing_off.is_set() and len(attempts) == 1


def _usage(monkeypatch, tmp_path) -> str:
    monkeypatch.setenv("SEARCH_COMPILE_WORKDIR", str(tmp_path))
    return str(tmp_path)


def test_a_ridden_out_restart_is_counted_on_the_episode(monkeypatch, delays, tmp_path):
    """Every retried attempt is counted on the episode's ``llm_usage``, so a
    run that rode out the serve's weather says how much it rode out."""
    workdir = _usage(monkeypatch, tmp_path)
    _serve(monkeypatch, [httpx.ConnectError("Connection refused")] * 2 + [503, 429])
    assert _call().choices[0].message.content == "ok"
    usage = llm_http.episode_usage(workdir, clear=True)
    assert (usage["requests"], usage["transport_retries"], usage["transport_failures"]) == (1, 4, 0)


@pytest.mark.parametrize("fault", [httpx.ConnectError("Connection refused"), 503],
                         ids=["connect", "status_503"])
def test_a_call_the_serve_outlasted_is_counted_as_a_transport_failure(monkeypatch, delays, tmp_path, fault):
    workdir = _usage(monkeypatch, tmp_path)
    _serve(monkeypatch, [fault] * 20)
    with pytest.raises((httpx.ConnectError, httpx.HTTPStatusError)):
        _call()
    usage = llm_http.episode_usage(workdir, clear=True)
    assert (usage["transport_retries"], usage["transport_failures"]) == (6, 1)


def test_a_request_the_serve_refuses_is_no_transport_fault(monkeypatch, delays, tmp_path):
    workdir = _usage(monkeypatch, tmp_path)
    _serve(monkeypatch, [400])
    with pytest.raises(httpx.HTTPStatusError):
        _call()
    usage = llm_http.episode_usage(workdir, clear=True)
    assert (usage["transport_retries"], usage["transport_failures"]) == (0, 0)
