"""Leg accuracy is the median and max end-of-leg error over the completed sensing legs only.

A leg the budget cut ends wherever the budget ran out, hundreds of metres
short; a leg the budget never let start has no end. Both are counted and left
out, so the distances describe where a flown leg puts the drone. An episode
that flew and left no trajectory is refused rather than left out.
"""

from __future__ import annotations

import math
import statistics

import pytest

from benchmarks.citynav.analysis import leg_accuracy as la
from benchmarks.citynav.analysis.replay import refly
from tests.citynav.synthetic_run import episode, finish_run, flown_episode

TARGET = (0.0, 100.0)
OFF_GRID = (13.0, 101.0)


def test_cut_and_unstarted_legs_are_counted_and_left_out(tmp_path, capsys, replay_cfg):
    cfg = replay_cfg
    flown_episode(tmp_path, "two", cfg, stops=[(0.0, 100.0), (0.0, 200.0)], commit=TARGET, target=TARGET)
    # The second leg is 1,300 m: the budget cuts it.
    flown_episode(tmp_path, "cut", cfg, stops=[(0.0, 100.0), (0.0, 1500.0)], commit=TARGET, target=TARGET)
    # The first leg is cut, so the second never starts.
    flown_episode(tmp_path, "never", cfg, stops=[(0.0, 1500.0), (0.0, 100.0)], commit=TARGET, target=TARGET)
    # Off the 5 m lattice and an odd altitude away: a nonzero error on both axes.
    flown_episode(tmp_path, "off", cfg, stops=[OFF_GRID], stop_alts=[55.0], commit=TARGET, target=TARGET)
    finish_run(tmp_path)

    r = la.read(tmp_path, cfg)
    assert (r["episodes"], len(r["completed"]), r["cut"], r["not_started"]) == (4, 4, 2, 1)

    # Where the walk alone ends on the off-lattice stop: the replay with no commit.
    traj = {"tour_xy": [list(OFF_GRID)], "tour_alts": [55.0], "tour_fids": ["b"],
            "start_xy": [0.0, 0.0], "start_alt_m": 50.0, "start_heading_deg": 0.0}
    state = refly(cfg, 200, traj)[1]
    off_h = math.dist(state.pose_xy, OFF_GRID)
    off_z = abs(state.altitude_m - 55.0)
    assert off_h > 0.0 and off_z > 0.0
    h = sorted(d for d, _ in r["completed"])
    assert h == pytest.approx([0.0, 0.0, 0.0, off_h])
    assert statistics.median(h) == 0.0  # the median, not the mean of 0.25 * off_h

    la.render(la.summary(tmp_path, r))
    out = capsys.readouterr().out
    assert "4 completed, 2 cut by the budget, 1 never started" in out
    assert f"median 0.00 m, max {off_h:.2f} m" in out
    assert f"altitude error: median 0.00 m, max {off_z:.2f} m" in out


def test_a_flown_episode_without_its_trajectory_refuses(tmp_path, replay_cfg):
    cfg = replay_cfg
    flown_episode(tmp_path, "two", cfg, stops=[(0.0, 100.0), (0.0, 200.0)], commit=TARGET, target=TARGET)
    episode(tmp_path, "abort", sr=0, steps=0)  # never flew: no legs, and nothing missing
    # Raised mid-replay, before the replay wrote its record: no legs to read.
    episode(tmp_path, "raised", sr=0, steps=12, status="crashed", commit_path="crash", commit_fid=None)
    finish_run(tmp_path)
    assert la.read(tmp_path, cfg)["episodes"] == 1
    episode(tmp_path, "lost", sr=0, steps=40)  # flew, but its trajectory is not on disk
    finish_run(tmp_path)
    with pytest.raises(SystemExit, match="lost flew but left no run/compliant_trajectory.json"):
        la.read(tmp_path, cfg)
