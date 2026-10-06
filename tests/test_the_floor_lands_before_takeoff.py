"""The pre-flight floor is on disk, as ``flying``, before the sweep starts.

An attempt killed mid-flight leaves its pre-flight plan in ``episode.json``
under ``status: flying`` (never scored), and the landed row replaces it.
Vacuity floor: the floor is read from disk at the moment the sweep starts,
and the landed row is the scored one.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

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


def test_the_floor_is_flying_when_the_sweep_starts(tmp_path, monkeypatch):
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
    monkeypatch.setattr(rc, "_make_perception", lambda cfg: SimpleNamespace(
        concept_provider=ReasonerUnionConceptProvider(),
        detect=lambda obs, pose_xy, instruction_hint=None: [],
    ))
    monkeypatch.setattr(SearchLoop, "update_compile", lambda self, **kw: None)
    monkeypatch.setattr(SearchLoop, "judge_tour_end", lambda self, **kw: None)
    seen: dict = {}

    def _sweep(**_kw):
        seen["floor"] = json.loads((workdir / _episodes.EPISODE_JSON).read_text())
        return dict.fromkeys(rc._STOP_PHASES, 0.0), 0

    monkeypatch.setattr(rc, "_compliant_parallel_sweep", _sweep)
    cfg = rc.RunConfig(sensor="nadir_1008_90", flight_model=FlightModelConfig())
    cfg.perception_resume_mask_cache = False
    row, infra = episode_runner.run_episode(
        _ROW, cfg, {"birmingham_block_1": [{}]}, SimpleNamespace(workdir=None), tmp_path,
        workdir=workdir,
    )
    floor = seen["floor"]
    assert floor["status"] == _episodes.STATUS_FLYING and floor["provisional"] is True
    assert floor["workdir"] == str(workdir) and floor["pred_xy"] == [0.0, 60.0]
    assert infra is None and row["status"] == "ok"
    assert json.loads((workdir / _episodes.EPISODE_JSON).read_text())["status"] == "ok"
