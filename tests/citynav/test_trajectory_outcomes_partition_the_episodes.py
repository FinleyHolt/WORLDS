"""Fig. 2's flows partition the scored episodes, and every entered-and-left episode ends one way.

Entered (OSR) splits into finished (SR) and entered-and-left; the rest never
entered. An entered-and-left episode either completed its final transit (to a
selected point outside the region, or inside it with the discrete approach
finishing outside), carried no commit leg because the selection came after
motion ended, or ran out of budget before or during the final transit. The
budget cases are told apart by the actions the replay recorded the walk
spending. An entered-and-left episode that left no trajectory is refused,
never an ending of its own.
"""

from __future__ import annotations

import pytest

from benchmarks.citynav.analysis import trajectory_outcomes as to
from tests.citynav.synthetic_run import (
    episode,
    finish_run,
    flown_episode,
    write_json,
)

TARGET = (0.0, 100.0)


def _root(tmp_path, replay_cfg):
    cfg = replay_cfg
    flown_episode(tmp_path, "finished", cfg, stops=[(0.0, 30.0)], commit=TARGET, target=TARGET)
    flown_episode(tmp_path, "never", cfg, stops=[(0.0, 30.0)], commit=(0.0, 60.0), target=(300.0, 0.0))
    # Flies over the target at its stop, then commits 200 m past it.
    flown_episode(tmp_path, "sel_out", cfg, stops=[TARGET], commit=(0.0, 300.0), target=TARGET)
    # The walk ends at the second stop with no commit leg; a fallback names a
    # point afterwards, and in the second episode nothing at all.
    flown_episode(tmp_path, "fallback", cfg, stops=[TARGET, (0.0, 300.0)], commit=None,
                  pred=(500.0, 500.0), target=TARGET, commit_path="rank0_consensus")
    flown_episode(tmp_path, "fallback_none", cfg, stops=[TARGET, (0.0, 300.0)], commit=None,
                  target=TARGET, commit_path="none", commit_fid=None)
    # 1,500 m of walk is 300 forward moves: the budget ends before the transit.
    flown_episode(tmp_path, "before", cfg, stops=[TARGET, (0.0, 1500.0)], commit=TARGET, target=TARGET)
    # 800 m of walk fits; the 700 m back to the commit does not.
    flown_episode(tmp_path, "during", cfg, stops=[TARGET, (0.0, 800.0)], commit=TARGET, target=TARGET)
    # The selected point is inside the region; the approach finished outside.
    wd = episode(tmp_path, "sel_in", sr=0, osr=1, sr_pred=1, steps=50)
    write_json(wd / "run" / "compliant_trajectory.json",
               {"descent_xy": [0.0, 119.0], "n_steps": 50, "max_steps": 200, "commit_reached": True,
                "walk_steps": 30, "leg_end_poses": [[0.0, 100.0, 50.0], [0.0, 120.0, 50.0]]})
    # Raised after its replay: counted apart, whatever its trajectory says.
    flown_episode(tmp_path, "crashed", cfg, stops=[TARGET], commit=(0.0, 300.0), target=TARGET,
                  status="crashed", commit_path="crash", commit_fid=None)
    finish_run(tmp_path)


def test_every_episode_lands_in_one_flow_and_one_ending(tmp_path, capsys, replay_cfg):
    _root(tmp_path, replay_cfg)
    r = to.read(tmp_path)
    assert (r["n"], r["finished"], r["entered_left"], r["never_entered"]) == (9, 1, 7, 1)
    assert r["sr_without_entry"] == 0
    assert {key: r[key] for key, _ in to.ENDINGS} == {
        "selected_outside": 1,
        "fallback_after_motion": 2,
        "budget_before_transit": 1,
        "budget_during_transit": 1,
        "selected_inside": 1,
        "crashed": 1,
    }
    assert r["fallback_without_commit"] == 1

    to.render(r)
    out = capsys.readouterr().out
    assert "against the 20 m region" in out
    assert "  entered                8/9 (88.9%)" in out
    assert "    entered and left     7/9 (77.8%)" in out
    assert "  never entered          1/9 (11.1%)" in out
    assert "incorrect positional selection 1/7 (14.3%); movement-budget exhaustion 2/7 (28.6%)" in out


def test_a_trajectory_an_earlier_runner_wrote_is_refused(tmp_path):
    wd = episode(tmp_path, "old", sr=0, osr=1)
    write_json(wd / "run" / "compliant_trajectory.json",
               {"descent_xy": [0.0, 119.0], "n_steps": 200, "max_steps": 200, "commit_reached": False})
    finish_run(tmp_path)
    with pytest.raises(SystemExit, match="walk_steps"):
        to.read(tmp_path)


def test_a_restriction_covers_only_the_restricted_episodes(tmp_path, replay_cfg):
    _root(tmp_path, replay_cfg)
    r = to.read(tmp_path, only={"finished", "during"})
    assert (r["n"], r["finished"], r["entered_left"], r["budget_during_transit"]) == (2, 1, 1, 1)


def test_an_entered_and_left_episode_without_its_trajectory_refuses(tmp_path, replay_cfg):
    cfg = replay_cfg
    flown_episode(tmp_path, "finished", cfg, stops=[(0.0, 30.0)], commit=TARGET, target=TARGET)
    episode(tmp_path, "lost", sr=0, osr=1)  # flew, but its trajectory is not on disk
    finish_run(tmp_path)
    with pytest.raises(SystemExit, match="lost entered the region and left it but left no run/"):
        to.read(tmp_path)
