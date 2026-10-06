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
from types import SimpleNamespace

import httpx
import pytest

from benchmarks.citynav import episodes as _episodes
from benchmarks.citynav.run_benchmark import episode_runner
from worlds.bench import run_citynav as rc
from worlds.bench.eval import WorldBounds
from worlds.bench.flight_model import FlightModelConfig
from worlds.perception.concepts import ReasonerUnionConceptProvider
from worlds.search import SearchLoop
from worlds.sws.graph.model import ObjectGraph

_ROW = {
    "area": "birmingham", "block": "1", "descriptions": ["the red car"],
    "ann_ids": [7], "target_positions": [[0.0, 10.0, 0.0]], "trajectory": [[0.0, 0.0, 120.0]],
}


def _fly(tmp_path, monkeypatch, raising):
    """One episode through the batch runner, its sweep or scoring raising."""
    workdir = tmp_path / "citynav_20260101_000000_ep"
    turn = workdir / "compile" / "turn_0000"
    turn.mkdir(parents=True)
    (turn / "tour.json").write_text(json.dumps({"stops": [
        {"stop_id": "stop_000", "pose": {"x": 0.0, "y": 60.0, "alt_m": 120.0, "heading_deg": 0.0}},
    ]}))
    assets = rc.BlockAssets(
        map_name="birmingham_block_1",
        bounds=WorldBounds(x_min=-100.0, y_min=-100.0, x_max=100.0, y_max=100.0),
        cell_size_m=2.0, scene=[], grid_shape=(100, 100), base_features={},
    )
    monkeypatch.setattr(rc, "_load_block_assets", lambda map_name, cell_size_m: assets)
    monkeypatch.setattr(rc, "load_graph", lambda stem: ObjectGraph(nodes={}, edges={}, cell_size_m=2.0))
    monkeypatch.setattr(rc, "attach_mask_cache", lambda *a, **k: None)
    monkeypatch.setattr(rc, "crop_observation", lambda *a, **k: None)
    monkeypatch.setattr(rc, "_make_perception", lambda cfg: SimpleNamespace(
        concept_provider=ReasonerUnionConceptProvider(),
        detect=lambda obs, pose_xy, instruction_hint=None: [],
    ))
    monkeypatch.setattr(SearchLoop, "update_compile", lambda self, **kw: None)
    monkeypatch.setattr(SearchLoop, "judge_tour_end", lambda self, **kw: None)
    for name, exc in raising.items():
        def _raise(*_a, _exc=exc, **_k):
            raise _exc
        monkeypatch.setattr(rc, name, _raise)
    cfg = rc.RunConfig(
        sensor="nadir_1008_90", flight_model=FlightModelConfig(),
    )
    cfg.perception_resume_mask_cache = False
    return episode_runner.run_episode(
        _ROW, cfg, {"birmingham_block_1": [{}]}, SimpleNamespace(workdir=None), tmp_path,
        workdir=workdir,
    )


def _ledger(tmp_path) -> list[dict]:
    text = (tmp_path / _episodes.EPISODES_JSONL).read_text()
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def test_an_algorithm_crash_lands_scored_with_its_traceback(tmp_path, monkeypatch):
    row, infra = _fly(tmp_path, monkeypatch, {"_compliant_parallel_sweep": KeyError("buildings_9")})
    assert infra is None and row is not None
    (landed,) = _ledger(tmp_path)
    assert landed["status"] == "crashed" and landed["commit_path"] == "crash"
    assert landed["error"] == "KeyError: 'buildings_9'" and "_raise" in landed["traceback"]
    m = landed["metrics"]
    # Nothing was flown: the drone is at its start, 10 m from the target.
    assert (m["SR"], m["OSR"], m["spl_pos"], m["steps_taken"]) == (0, 0, 0.0, 0)
    assert m["NE"] == 10.0 and landed["final_pos_xy"] == [0.0, 0.0]


def test_a_crash_after_the_replay_keeps_the_oracle_of_what_flew(tmp_path, monkeypatch):
    _fly(tmp_path, monkeypatch, {"_finish_episode": ValueError("bad score")})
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
def test_an_outage_is_an_infra_attempt_named_by_its_class(tmp_path, monkeypatch, exc, infra):
    row, why = _fly(tmp_path, monkeypatch, {"_compliant_parallel_sweep": exc})
    assert row is None and why == infra
    assert not (tmp_path / _episodes.EPISODES_JSONL).exists()


def test_a_request_the_serve_refuses_is_the_methods_failure(tmp_path, monkeypatch):
    """A 4xx is a request the method built wrong (an oversize prompt, a
    malformed body): re-sending it fails the same way, so it is scored, not
    re-queued forever."""
    refused = httpx.HTTPStatusError(
        "400 Bad Request", request=httpx.Request("POST", "http://serve.invalid/v1"),
        response=httpx.Response(400),
    )
    row, infra = _fly(tmp_path, monkeypatch, {"_compliant_parallel_sweep": refused})
    assert infra is None and row is not None
    (landed,) = _ledger(tmp_path)
    assert landed["status"] == "crashed" and landed["error"].startswith("HTTPStatusError")
