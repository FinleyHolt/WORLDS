"""An episode that aborts before takeoff scores SR, OSR and SPL of zero.

No plan survives the pre-flight compile, so nothing is committed and the
drone never flies. Its start pose here lies 10 m from the target, inside the
ring: zeroing only the ``*_to_goal`` keys left ``SR``, ``OSR`` and
``spl_pos`` -- the keys every reader scores -- at the start pose's hit. NE
stays the honest start-to-target distance. The compile the episode spent is
on the row like any other's: its wall and its tokens. Vacuity floor: the
row never flew and carries every key.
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
    rec = rc._run_episode(citynav_row(), SimpleNamespace(workdir=tmp_path), replay_cfg, row_index=0)
    m = rec["metrics"]
    assert (m["SR"], m["OSR"], m["spl_pos"], m["sr_pred"]) == (0, 0, 0.0, 0)
    assert m["NE"] == 10.0 and m["steps_taken"] == 0
    assert rec["visited_xy"] == [[0.0, 0.0]] and rec["final_pos_xy"] == [0.0, 0.0]
    assert m["wall_s"] >= 0.05
    assert set(rec["llm_usage"]) >= {"requests", "prompt_tokens", "completion_tokens", "cancelled", "timed_out"}


def test_the_abort_names_what_the_compile_launched_and_lost(caplog):
    """The no-tour line reads the ensemble the compiler records: how many
    Reasoners it launched, and which survived or broke."""
    import logging

    from benchmarks.citynav.run import preflight

    caplog.set_level(logging.ERROR, logger="benchmarks.citynav.run.preflight")
    episode = SimpleNamespace(description="the red car")
    ensemble = {"launch_l": 5, "alive_rids": [], "broken_rids": [0, 1, 2, 3, 4]}
    assert preflight._no_tour({"ensemble": ensemble}, episode) == "all_reasoners_broken"
    (line,) = [r.getMessage() for r in caplog.records]
    assert "launch_l=5" in line and "broken_rids=[0, 1, 2, 3, 4]" in line
