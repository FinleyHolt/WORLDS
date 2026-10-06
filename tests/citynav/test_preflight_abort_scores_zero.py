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

from benchmarks.citynav.run import episode as rc
from worlds.search import SearchLoop


def test_an_aborted_episode_scores_zero_inside_the_ring(
    tmp_path, monkeypatch, stub_block, replay_cfg, citynav_row,
):
    monkeypatch.setenv("SEARCH_COMPILE_WORKDIR", str(tmp_path))
    stub_block()
    monkeypatch.setattr(SearchLoop, "update_compile", lambda self, **kw: time.sleep(0.05))
    replay_cfg.perception_resume_mask_cache = False
    rec = rc._run_episode(citynav_row(), SimpleNamespace(workdir=tmp_path),
                          {"birmingham_block_1": [{}]}, replay_cfg, row_index=0)
    m = rec["metrics"]
    assert m["no_tour_reason"] == "no_plans"
    assert (m["SR"], m["OSR"], m["spl_pos"]) == (0, 0, 0.0)
    assert (m["sr_pos_to_goal"], m["osr_pos_to_goal"]) == (0, 0)
    assert m["NE"] == 10.0 and m["steps_taken"] == 0
    assert rec["visited_xy"] == [[0.0, 0.0]] and rec["final_pos_xy"] == [0.0, 0.0]
    assert m["compile_s"] >= 0.05
    assert set(rec["llm_usage"]) >= {"requests", "prompt_tokens", "completion_tokens", "cancelled", "timed_out"}
