"""The row counts the failures the episode survived without scoring them.

A SAHI tile the segmenter could not answer leaves that tile's objects out of
the frame, and a Reasoner round its retries could not carry through the
serve's weather ends without a ranking; neither stops the episode, so each
is counted on the row (``metrics.sam_tiles_failed``,
``metrics.stop_rounds_lost_to_transport``) where a reader can see what a
flaky serve cost. Vacuity floor: one round really is lost and three tiles
really failed, and the row is the episode's scored one.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import worlds.search.reasoning.reasoner_loop as reasoner_loop
from benchmarks.citynav.run_benchmark import episode_runner
from worlds.bench import run_citynav as rc
from worlds.bench.eval import WorldBounds
from worlds.bench.flight_model import FlightModelConfig
from worlds.perception.concepts import ReasonerUnionConceptProvider
from worlds.search import SearchLoop
from worlds.search.reasoning.reasoner_agent import Reasoner
from worlds.search.reasoning.reasoner_loop import CarryOnReply
from worlds.sws.graph.model import ObjectGraph

_ROW = {
    "area": "birmingham", "block": "1", "descriptions": ["the red car"],
    "ann_ids": [7], "target_positions": [[0.0, 10.0, 0.0]], "trajectory": [[0.0, 0.0, 120.0]],
}


def test_the_row_counts_lost_rounds_and_failed_tiles(tmp_path, monkeypatch):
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
        concept_provider=ReasonerUnionConceptProvider(), sahi_tiles_failed=3,
        detect=lambda obs, pose_xy, instruction_hint=None: [],
    ))

    def _compiled(self, **_kw):
        self.state.last_intel_text = "the red car"
        self.state.reasoner_alive_rids = {0}
        self.state.reasoners = {0: Reasoner(vllm_url="", model="m")}

    monkeypatch.setattr(SearchLoop, "update_compile", _compiled)
    monkeypatch.setattr(SearchLoop, "judge_tour_end", lambda self, **kw: None)
    monkeypatch.setattr(reasoner_loop, "advance_reasoner_one_round",
                        lambda **_kw: CarryOnReply(note="transient_failures: ConnectError"))
    cfg = rc.RunConfig(sensor="nadir_1008_90", flight_model=FlightModelConfig())
    cfg.perception_resume_mask_cache = False
    row, infra = episode_runner.run_episode(
        _ROW, cfg, {"birmingham_block_1": [{}]}, SimpleNamespace(workdir=None), tmp_path,
        workdir=workdir,
    )
    assert infra is None and row["status"] == "ok"
    assert row["metrics"]["sam_tiles_failed"] == 3
    assert row["metrics"]["stop_rounds_lost_to_transport"] == 1
