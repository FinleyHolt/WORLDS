"""Discovery's base URL is the one every chat call posts under.

``SEARCH_REASONER_URL`` may name the serve with or without its ``/v1``
root. Discovery probes ``<base>/models`` and the transport posts to
``<base>/chat/completions``; a base without ``/v1`` once passed the probe
(which appended it) while every chat call 404ed. Discovery settles the
base once, and the probe and the chat call share it.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from worlds.llm import endpoint_spec
from worlds.llm import http as llm_http
from tests.wire import POLL_INTERVAL_S

_CHAT_REPLY = {
    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}


class _OpenAIRoot(BaseHTTPRequestHandler):
    """Answers only under ``/v1``, as an OpenAI-compatible serve does."""

    def _reply(self, status: int, body: dict) -> None:
        raw = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):  # noqa: N802 - http.server's handler name
        if self.path == "/v1/models":
            self._reply(200, {"data": [{"id": "inkling-small", "max_model_len": 262144}]})
        else:
            self._reply(404, {"error": self.path})

    def do_POST(self):  # noqa: N802 - http.server's handler name
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if self.path == "/v1/chat/completions":
            self._reply(200, _CHAT_REPLY)
        else:
            self._reply(404, {"error": self.path})

    def log_message(self, *args):
        pass


@pytest.fixture
def serve():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _OpenAIRoot)
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": POLL_INTERVAL_S},
                     daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("suffix", ["", "/", "/v1", "/v1/"])
def test_with_or_without_v1_the_chat_call_reaches_the_serve(serve, suffix, monkeypatch):
    monkeypatch.setattr(endpoint_spec, "_require_tokenizer", lambda model_id: (model_id, None))
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    spec = endpoint_spec.discover(serve + suffix)
    assert spec.base_url == serve + "/v1"
    assert spec.model_id == "inkling-small"
    resp = llm_http.chat_completions_raw(
        spec.base_url, None, timeout=60.0, max_retries=0, model=spec.model_id,
        messages=[{"role": "user", "content": "hi"}],
    )
    assert resp.choices[0].message.content == "ok"
