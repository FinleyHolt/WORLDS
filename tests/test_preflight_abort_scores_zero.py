"""An episode that aborts before takeoff scores SR, OSR and SPL of zero.

No plan survives the pre-flight compile, so nothing is committed and the
drone never flies. Its start pose here lies 10 m from the target, inside the
ring: zeroing only the ``*_to_goal`` keys left ``SR``, ``OSR`` and
``spl_pos`` -- the keys every reader scores -- at the start pose's hit. NE
stays the honest start-to-target distance. The compile the episode spent is
on the row like any other's: its wall and its tokens. Vacuity floor: the
abort branch is the one taken (``no_tour_reason``) and the row carries every
key.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

from worlds.bench import run_citynav as rc
from worlds.bench.eval import WorldBounds
from worlds.search import SearchLoop
from worlds.sws.graph.model import ObjectGraph


def test_an_aborted_episode_scores_zero_inside_the_ring(tmp_path, monkeypatch):
    monkeypatch.setenv("SEARCH_COMPILE_WORKDIR", str(tmp_path))
    assets = rc.BlockAssets(
        map_name="birmingham_block_1",
        bounds=WorldBounds(x_min=-100.0, y_min=-100.0, x_max=100.0, y_max=100.0),
        cell_size_m=2.0, scene=[], grid_shape=(100, 100), base_features={}, raster=None,
    )
    monkeypatch.setattr(rc, "_load_block_assets", lambda map_name, cell_size_m: assets)
    monkeypatch.setattr(rc, "load_graph", lambda stem: ObjectGraph(nodes={}, edges={}, cell_size_m=2.0))
    monkeypatch.setattr(rc, "attach_mask_cache", lambda *a, **k: None)
    monkeypatch.setattr(SearchLoop, "update_compile", lambda self, **kw: time.sleep(0.05))
    cfg = rc.RunConfig(
        planner="tour", fov_m=0.0, sensor="nadir_1008_90", tile_scope="per_block",
        compliant_parallel=True, observation_backend="ortho",
    )
    cfg.perception_resume_mask_cache = False
    row = {
        "area": "birmingham", "block": "1", "descriptions": ["the red car"],
        "ann_ids": [7], "target_positions": [[0.0, 10.0, 0.0]], "trajectory": [[0.0, 0.0, 120.0]],
    }
    rec = rc._run_episode(row, SimpleNamespace(workdir=tmp_path), {"birmingham_block_1": [{}]}, cfg, row_index=0)
    m = rec["metrics"]
    assert m["no_tour_reason"] == "no_plans"
    assert (m["SR"], m["OSR"], m["spl_pos"]) == (0, 0, 0.0)
    assert (m["sr_pos_to_goal"], m["osr_pos_to_goal"]) == (0, 0)
    assert m["NE"] == 10.0 and m["steps_taken"] == 0
    assert rec["visited_xy"] == [[0.0, 0.0]] and rec["final_pos_xy"] == [0.0, 0.0]
    assert m["compile_s"] >= 0.05
    assert set(rec["llm_usage"]) >= {"requests", "prompt_tokens", "completion_tokens", "cancelled", "timed_out"}
