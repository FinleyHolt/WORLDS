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
    return llm_http._chat_completions_raw(
        "http://reasoner.invalid/v1", None, model="m",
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


def test_the_backoff_wakes_when_the_call_is_cancelled(monkeypatch):
    _serve(monkeypatch, [httpx.ConnectError("Connection refused")] * 20)
    cancel = threading.Event()
    threading.Timer(0.3, cancel.set).start()
    t0 = time.monotonic()
    with pytest.raises(llm_http.CallCancelled):
        _call(cancel_event=cancel)
    assert time.monotonic() - t0 < 1.0
