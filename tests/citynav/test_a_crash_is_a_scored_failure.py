"""An episode the method crashes on lands as a scored failure; an outage re-queues.

A real algorithm failure is never excluded from SR: it lands on the ledger
as a scored zero with its error and traceback, under ``status: crashed`` and
``commit_path: crash`` so the readers count it. Only an infrastructure
failure (a transport fault, a segmenter outage, a CUDA OOM) is an attempt
that never got a fair run: no row is scored and the episode is flown again.
OSR reads what the replay flew, when it flew. Vacuity floor: the crash row
carries every scored key and its traceback names the raising frame.
"""

from __future__ import annotations

import json

import httpx
import pytest

from benchmarks.citynav import episodes as _episodes
from benchmarks.citynav.run import episode as rc


@pytest.fixture
def crash(fly, monkeypatch):
    """``crash({name: exc})``: one episode with each named runner function raising."""

    def run(raising: dict):
        for name, exc in raising.items():
            def _raise(*_a, _exc=exc, **_k):
                raise _exc
            monkeypatch.setattr(rc, name, _raise)
        return fly(update_compile=lambda self, **kw: None)

    return run


def _ledger(tmp_path) -> list[dict]:
    text = (tmp_path / _episodes.EPISODES_JSONL).read_text()
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def test_an_algorithm_crash_lands_scored_with_its_traceback(tmp_path, crash):
    row, infra = crash({"run_pass_sweep": KeyError("buildings_9")})
    assert infra is None and row is not None
    (landed,) = _ledger(tmp_path)
    assert landed["status"] == "crashed" and landed["commit_path"] == "crash"
    assert landed["error"] == "KeyError: 'buildings_9'" and "_raise" in landed["traceback"]
    m = landed["metrics"]
    # Nothing was flown: the drone is at its start, 10 m from the target.
    assert (m["SR"], m["OSR"], m["spl_pos"], m["steps_taken"]) == (0, 0, 0.0, 0)
    assert m["NE"] == 10.0 and landed["final_pos_xy"] == [0.0, 0.0]


def test_a_crash_after_the_replay_keeps_the_oracle_of_what_flew(tmp_path, crash):
    crash({"finish_episode": ValueError("bad score")})
    (landed,) = _ledger(tmp_path)
    m = landed["metrics"]
    # The replay flew north through the target's ring to the stop at y=60.
    assert landed["status"] == "crashed" and m["steps_taken"] > 0
    assert (m["SR"], m["OSR"], m["spl_pos"]) == (0, 1, 0.0)


@pytest.mark.parametrize("exc, infra", [
    (httpx.ConnectError("Connection refused"), "ConnectError"),
    (type("SamServerOutage", (RuntimeError,), {})("no replica answered"), "SamServerOutage"),
    (RuntimeError("CUDA error: out of memory"), "cuda_oom"),
])
def test_an_outage_is_an_infra_attempt_named_by_its_class(tmp_path, crash, exc, infra):
    row, why = crash({"run_pass_sweep": exc})
    assert row is None and why == infra
    assert not (tmp_path / _episodes.EPISODES_JSONL).exists()


def test_a_request_the_serve_refuses_is_the_methods_failure(tmp_path, crash):
    """A 4xx is a request the method built wrong (an oversize prompt, a
    malformed body): re-sending it fails the same way, so it is scored, not
    re-queued forever."""
    refused = httpx.HTTPStatusError(
        "400 Bad Request", request=httpx.Request("POST", "http://serve.invalid/v1"),
        response=httpx.Response(400),
    )
    row, infra = crash({"run_pass_sweep": refused})
    assert infra is None and row is not None
    (landed,) = _ledger(tmp_path)
    assert landed["status"] == "crashed" and landed["error"].startswith("HTTPStatusError")
