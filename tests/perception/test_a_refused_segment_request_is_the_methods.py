"""A ``/segment`` request the segmenter refuses is the client's own fault, not an outage.

A 4xx (other than the serve's weather, 408 and 429) is the request the
client built, refused: the same request to any replica is refused the same
way. It once failed each tile quietly, so a frame whose every tile was
refused raised ``SamServerOutage``, which is infra, and the episode was
re-queued on every resume and never scored. It now raises
``SamRequestRefused``, which the runner lands ``crashed``: a scored zero
carrying its traceback, flown once
(``tests/citynav/test_a_refused_segment_request_lands_crashed.py``). A 408 or
429 moves the call to another replica like a 5xx.
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

import worlds.perception.sam.detect_client as dc
from worlds.search.reasoning.errors import is_infra_fault
from tests.wire import POLL_INTERVAL_S


@pytest.fixture
def replicas(monkeypatch):
    """Two local ``/segment`` replicas answering the scripted statuses in
    turn (then 200); yields ``(urls, script, seen)``."""
    script: dict[int, list[int]] = {0: [], 1: []}
    seen: list[tuple[int, int]] = []
    servers = []
    for idx in (0, 1):
        class Handler(BaseHTTPRequestHandler):
            replica = idx

            def do_POST(self):  # http.server's name
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                queue = script[self.replica]
                status = queue.pop(0) if queue else 200
                seen.append((self.replica, status))
                body = json.dumps({"detail": "concepts: too many items"} if status != 200
                                  else {"image_shape_hw": [1008, 1008], "detections": []}).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_a):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": POLL_INTERVAL_S},
                         daemon=True).start()
        servers.append(server)
    monkeypatch.setattr(dc, "time", SimpleNamespace(sleep=lambda _s: None, perf_counter=time.perf_counter))
    yield [f"http://127.0.0.1:{s.server_address[1]}" for s in servers], script, seen
    for s in servers:
        s.shutdown()
        s.server_close()


def _picker(urls):
    turn = iter(range(100))
    return lambda: urls[next(turn) % len(urls)]


def test_a_refused_request_raises_the_methods_error_at_once(replicas):
    urls, script, seen = replicas
    script[0] = [422]
    with pytest.raises(dc.SamRequestRefused, match="422") as caught:
        dc._post_segment_avoid_stale_pool(picker=_picker(urls), json_body={"image_b64": ""})
    assert seen == [(0, 422)]
    assert is_infra_fault(caught.value) is False


@pytest.mark.parametrize("status", [408, 429])
def test_the_serves_weather_moves_the_call_to_another_replica(replicas, status):
    urls, script, seen = replicas
    script[0] = [status]
    payload = dc._post_segment_avoid_stale_pool(picker=_picker(urls), json_body={"image_b64": ""})
    assert payload == {"image_shape_hw": [1008, 1008], "detections": []}
    assert seen == [(0, status), (1, 200)]
