"""A code defect anywhere in the episode lands the row ``crashed``.

The compile, the per-stop prep, the Reasoner rounds, the finalize and the
Judge each raise their defects out of the episode, so the row is a scored
zero under ``status: crashed`` with its traceback, never an ``ok`` row with
no commit (or a ``no_plans`` abort) that reads as the method's honest
answer. Vacuity floor: each injected defect is the one the traceback names.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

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


def _defect(*_a, **_k):
    raise KeyError("injected_defect")


def _fly(tmp_path, monkeypatch, injected: dict):
    workdir = tmp_path / "citynav_20260101_000000_ep"
    turn = workdir / "compile" / "turn_0000"
    turn.mkdir(parents=True)
    (turn / "tour.json").write_text(json.dumps({"stops": [
        {"stop_id": "stop_000", "pose": {"x": 0.0, "y": 60.0, "alt_m": 120.0, "heading_deg": 0.0},
         "observations": [{"target_fid": "buildings_1", "question_ids": ["r0::q1"]}]},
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
    monkeypatch.setattr(SearchLoop, "judge_tour_end", lambda self, **kw: None)
    for name, fn in injected.items():
        monkeypatch.setattr(SearchLoop, name, fn)
    cfg = rc.RunConfig(sensor="nadir_1008_90", flight_model=FlightModelConfig())
    cfg.perception_resume_mask_cache = False
    return episode_runner.run_episode(
        _ROW, cfg, {"birmingham_block_1": [{}]}, SimpleNamespace(workdir=None), tmp_path,
        workdir=workdir,
    )


def _alive(self, **_kw):
    self.state.reasoner_alive_rids = {0}
    self.state.reasoners = {0: object()}
    self.state.last_intel_text = "the red car"


@pytest.mark.parametrize("injected", [
    {"_compile": _defect},
    {"update_compile": lambda self, **kw: None, "judge_tour_end": _defect},
    {"update_compile": lambda self, **kw: None, "advance_at_stop_prep": _defect},
    {"update_compile": lambda self, **kw: None, "_run_cross_pollination_sweep": _defect},
    {"update_compile": _alive, "advance_at_stop_reasoner_for_rid": _defect},
    {"update_compile": lambda self, **kw: None, "advance_at_stop_finalize": _defect},
], ids=["compile", "judge", "prep", "sweep", "reasoner_round", "finalize"])
def test_an_injected_defect_lands_crashed(tmp_path, monkeypatch, injected):
    row, infra = _fly(tmp_path, monkeypatch, injected)
    assert infra is None and row is not None
    (landed,) = [json.loads(line) for line in
                 (tmp_path / _episodes.EPISODES_JSONL).read_text().splitlines() if line.strip()]
    assert landed["status"] == "crashed" and landed["commit_path"] == "crash"
    assert landed["error"] == "KeyError: 'injected_defect'"
    assert "_defect" in landed["traceback"]
