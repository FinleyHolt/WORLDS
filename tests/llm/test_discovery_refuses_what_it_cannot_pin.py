"""Discovery reads one model and one window off the serve, or refuses to start.

``GET /v1/models`` must list one model with its ``max_model_len``. An endpoint
that lists several, or reports no window, is pinned with
``SEARCH_ENDPOINT_SPEC_OVERRIDE=<model_id>:<max_model_len>``: the id must be
served and a window the endpoint reports must equal the pin. The window must
leave the Reasoner an input budget. Every SAM replica answers ``/health`` as a
SAM service, and all name one model.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from tests.wire import POLL_INTERVAL_S
from worlds.llm import endpoint_spec
from worlds.llm.endpoint_spec import EndpointDiscoveryError, EndpointOverride


class _Serve:
    """A loopback server answering every GET with ``self.payload``."""

    def __init__(self, payload) -> None:
        self.payload = payload
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802 - http.server's handler name
                raw = json.dumps(owner.payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever,
                         kwargs={"poll_interval": POLL_INTERVAL_S}, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def serve(monkeypatch):
    monkeypatch.setattr(endpoint_spec, "_require_tokenizer", lambda model_id: (model_id, None))
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    made: list[_Serve] = []

    def make(payload) -> str:
        made.append(_Serve(payload))
        return made[-1].url

    yield make
    for s in made:
        s.close()


def _models(*entries) -> dict:
    return {"data": [{"id": i, "max_model_len": n} for i, n in entries]}


def test_one_served_model_is_read_with_its_window(serve):
    spec = endpoint_spec.discover(serve(_models(("inkling-small", 262_144))))
    assert (spec.model_id, spec.max_model_len) == ("inkling-small", 262_144)
    assert spec.input_budget == 262_144 - 40_000 - 1024


@pytest.mark.parametrize("payload, override, refusal", [
    (_models(("a", 262_144), ("b", 262_144)), None, "serves 2 models"),
    (_models(("a", None)), None, "reports no max_model_len"),
    ({"data": []}, None, "no served models"),
    (_models(("a", 262_144), ("b", 262_144)), EndpointOverride("c", 262_144), "pin does not match"),
    (_models(("a", 262_144)), EndpointOverride("a", 131_072), "reports 262144"),
    (_models(("a", 8192)), None, "below the 8000-token"),
])
def test_what_discovery_cannot_pin_is_refused(serve, payload, override, refusal):
    with pytest.raises(EndpointDiscoveryError, match=refusal):
        endpoint_spec.discover(serve(payload), override=override)


def test_a_pin_names_one_of_several_served_models(serve):
    url = serve(_models(("a", 262_144), ("b", None)))
    assert endpoint_spec.discover(url, override=EndpointOverride("b", 65_536)).max_model_len == 65_536


def test_the_reasoner_endpoint_is_one_url(serve):
    url = serve(_models(("a", 262_144)))
    with pytest.raises(EndpointDiscoveryError, match="comma-list"):
        endpoint_spec.discover(f"{url},{url}")


@pytest.mark.parametrize("health, refusal", [
    ([{"service": "segformer"}], "WRONG"),
    ([{"service": "sam3.1", "model_id": "facebook/sam3.1"},
      {"service": "sam3.1", "model_id": "facebook/sam3"}], "different models"),
])
def test_every_sam_replica_is_one_sam_model(serve, health, refusal):
    url = serve(_models(("a", 262_144)))
    sam = ",".join(serve(h) for h in health)
    with pytest.raises(EndpointDiscoveryError, match=refusal):
        endpoint_spec.discover(url, sam)


def test_the_sam_model_is_read_off_every_replica(serve):
    url = serve(_models(("a", 262_144)))
    health = {"service": "sam3.1", "model_id": "facebook/sam3.1"}
    sam = f"{serve(health)},{serve(health)}"
    assert endpoint_spec.discover(url, sam).sam_model_id == "facebook/sam3.1"
