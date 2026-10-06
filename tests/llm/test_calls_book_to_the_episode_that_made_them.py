"""A call's cost lands on the episode that made it, cancelled and timed-out calls included.

The workdir is process-global and a worker flies its episodes one after
another, so a call still in flight when the next episode starts must book
to the episode it started in. A cancelled call (a Reasoner culled by the
keep-first-M race, or past its stage deadline) is aborted on the wire and
its result is never used, and a call that times out never reports usage:
both are counted on the row, by number, so the cost table admits the
requests it could not price. The endpoint below is a local socket that
sleeps before answering. Vacuity floor: the slow endpoint was reached.
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

from worlds.llm import http as llm_http
from tests.wire import POLL_INTERVAL_S

RESPONSE = {
    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
    "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
}


def _call(**kwargs):
    return llm_http.chat_completions_raw(
        kwargs.pop("base_url", "http://reasoner.invalid/v1"), None,
        model="m", messages=[{"role": "user", "content": "a"}], **kwargs,
    )


@pytest.fixture
def slow_endpoint():
    """A local chat endpoint that answers after ``delay_s``; yields its URL
    and the list of requests it received."""
    received: list[float] = []

    class Handler(BaseHTTPRequestHandler):
        delay_s = 3.0

        def do_POST(self):  # http.server's name
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            received.append(time.monotonic())
            time.sleep(self.delay_s)
            body = json.dumps(RESPONSE).encode()
            try:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except OSError:
                pass  # the client hung up

        def log_message(self, *_a):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": POLL_INTERVAL_S},
                     daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}/v1", received
    server.shutdown()
    server.server_close()


def test_a_call_in_flight_across_an_episode_boundary_books_to_its_own(monkeypatch, tmp_path):
    a, b = tmp_path / "ep_a", tmp_path / "ep_b"
    monkeypatch.setenv("SEARCH_COMPILE_WORKDIR", str(a))

    def handler(request: httpx.Request) -> httpx.Response:
        # The worker moves on to the next episode while this call is out.
        monkeypatch.setenv("SEARCH_COMPILE_WORKDIR", str(b))
        return httpx.Response(200, json=RESPONSE)

    real_client = httpx.Client
    monkeypatch.setattr(
        llm_http.httpx, "Client",
        lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw),
    )
    _call(max_retries=0)
    assert llm_http.episode_usage(str(a), clear=True)["prompt_tokens"] == 10
    assert llm_http.episode_usage(str(b), clear=True)["requests"] == 0
    assert (a / "flight" / "llm" / "transcript.jsonl").is_file()


def test_a_cancelled_call_is_aborted_unused_and_counted(monkeypatch, tmp_path, slow_endpoint):
    url, received = slow_endpoint
    monkeypatch.setenv("SEARCH_COMPILE_WORKDIR", str(tmp_path))
    cancel = threading.Event()
    threading.Timer(0.3, cancel.set).start()
    t0 = time.monotonic()
    with pytest.raises(llm_http.CallCancelled):
        _call(base_url=url, max_retries=0, cancel_event=cancel)
    assert time.monotonic() - t0 < 2.0 and len(received) == 1
    usage = llm_http.episode_usage(str(tmp_path), clear=True)
    assert (usage["requests"], usage["prompt_tokens"], usage["cancelled"]) == (0, 0, 1)


def test_every_timed_out_attempt_is_counted(monkeypatch, tmp_path, slow_endpoint):
    url, received = slow_endpoint
    monkeypatch.setenv("SEARCH_COMPILE_WORKDIR", str(tmp_path))
    with pytest.raises(httpx.TimeoutException):
        _call(base_url=url, timeout=0.3, max_retries=1, backoff_s=0.0)
    assert len(received) == 2
    usage = llm_http.episode_usage(str(tmp_path), clear=True)
    assert (usage["requests"], usage["timed_out"]) == (0, 2)
