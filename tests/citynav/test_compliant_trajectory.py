"""The replay's scoring contract: the pose it flew to is the pose it is scored on.

The synthesized discrete trajectory scores its FINAL POSE -- no teleport
credit for the committed centroid. The replay flies every stop the reasoner
saw, in tour order, then the commit leg, each bounded by the full budget and
nothing else: a tour long enough to spend the budget leaves the drone
mid-walk, and that mid-walk pose is what the record carries. A commit decided
from imagery at stops the scored flight never reached is not credited.
"""

from __future__ import annotations

import json
import math
import os
from types import SimpleNamespace

import pytest

from benchmarks.citynav.run.action_snap import ALTITUDE_STEP_M, ARRIVAL_TOL_M
from benchmarks.citynav.run.replay import synthesize_compliant_trajectory

SIDECAR_KEYS = {
    "episode_id", "tour_fids", "tour_xy", "tour_alts", "descent_xy",
    "n_steps", "max_steps", "commit_reached",
    "walk_steps", "leg_end_poses", "start_xy", "start_alt_m", "start_heading_deg",
}


def _stops_reached(traj: dict) -> int:
    """The stops whose leg ended within the arrival tolerance of them."""
    return sum(math.dist(end[:2], xy) <= ARRIVAL_TOL_M
               for end, xy in zip(traj["leg_end_poses"], traj["tour_xy"]))


class _State:
    def __init__(self, target_xy=(100.0, 0.0)):
        self.pose_xy = (0.0, 0.0)
        self.altitude_m = 50.0
        self.heading_deg = 0.0
        self.visited_xy: list = []
        self.belief_snapshot = SimpleNamespace(
            confirmed_target_xy=target_xy, committed_descent_xy=None
        )

    def record_visit(self):
        self.visited_xy.append(self.pose_xy)


@pytest.fixture
def fly(monkeypatch, replay_cfg):
    """The control's replay, its budget set to ``max_steps``, over ``stops``
    to a commit at ``target_xy``."""
    return lambda tmp_path, **kw: _fly(tmp_path, monkeypatch, replay_cfg, **kw)


def _fly(tmp_path, monkeypatch, cfg, *, max_steps, stops, target_xy=(100.0, 0.0), alts=None,
         start=(0.0, 0.0)):
    monkeypatch.setenv("SEARCH_COMPILE_WORKDIR", str(tmp_path))
    cfg.max_steps = max_steps
    state = _State(target_xy)
    if target_xy is None:
        state.belief_snapshot = None
    alts = alts or [50.0] * len(stops)
    tour = SimpleNamespace(viewpoints=[
        SimpleNamespace(xy=xy, altitude_m=alt, fid=f"prior_{i}")
        for i, (xy, alt) in enumerate(zip(stops, alts))
    ])
    steps = synthesize_compliant_trajectory(
        cfg=cfg,
        state=state,
        episode=SimpleNamespace(episode_id="unit::0"),
        feature_tour=tour,
        start_pose_xyh=(start[0], start[1], 0.0),
        start_alt=50.0,
    )
    traj = json.loads((tmp_path / "run" / "compliant_trajectory.json").read_text())
    return state, steps, traj


def test_the_scored_pose_is_the_pose_the_drone_reached(tmp_path, fly):
    """One action of budget cannot reach a commit 100 m away. The honest final
    pose is what the record carries -- never the committed centroid."""
    state, _steps, traj = fly(tmp_path, max_steps=1, stops=[])
    assert traj["leg_end_poses"][-1][:2] == list(state.pose_xy)
    assert traj["commit_reached"] is False
    assert math.hypot(*state.pose_xy) < 100.0


def test_a_long_tour_spends_the_budget_walking(tmp_path, fly):
    """Nine stops at 5 m per forward action is far more walking than 60
    actions buys. The drone ends mid-walk, short of the stops it never reached
    and short of the commit; nothing is dropped to pay for the commit leg."""
    tol = ARRIVAL_TOL_M
    stops = [(0.0, 60.0 * (i + 1)) for i in range(9)]
    state, steps, traj = fly(
        tmp_path, max_steps=60, stops=stops, target_xy=(0.0, 40.0)
    )
    assert 0 < _stops_reached(traj) < len(stops)
    assert traj["commit_reached"] is False
    assert math.dist(state.pose_xy, (0.0, 40.0)) > tol
    assert steps <= 60


def test_a_short_tour_reaches_every_stop_and_the_commit(tmp_path, fly):
    """One stop and a commit well inside the budget: every stop is reached,
    the commit leg arrives, and the drone stands within one tolerance of the
    commit. Vacuity floor: the sidecar carries exactly the keys a reader may
    depend on."""
    tol = ARRIVAL_TOL_M
    stops = [(0.0, 20.0)]
    state, steps, traj = fly(
        tmp_path, max_steps=100, stops=stops, target_xy=(0.0, 43.0)
    )
    assert _stops_reached(traj) == len(stops)
    assert traj["commit_reached"] is True
    assert math.dist(state.pose_xy, (0.0, 43.0)) <= tol
    assert steps == traj["n_steps"] <= 100
    assert set(traj) == SIDECAR_KEYS
    # The walk's share of the budget, and where each leg ended: the stop,
    # then the commit leg at the scored pose.
    assert 0 < traj["walk_steps"] < traj["n_steps"]
    assert len(traj["leg_end_poses"]) == 2
    assert traj["leg_end_poses"][-1][:2] == list(state.pose_xy)


def test_the_final_approach_aims_at_the_commit(tmp_path, fly):
    """Upstream's executor steers at the goal itself and stops within reach
    of it (``gsamllavanav/evaluate.py::move`` over
    ``teacher/algorithm/lookahead.py``). The snap already stops at the 5 m
    lattice point nearest the aim, so a commit 96 m north ends at 95 m, 1 m
    short; aiming one tolerance past it flew on to 100 m, 4 m long."""
    state, _steps, traj = fly(
        tmp_path, max_steps=200, stops=[], target_xy=(0.0, 96.0)
    )
    assert abs(state.pose_xy[1] - 95.0) < 1e-6
    assert traj["commit_reached"] is True


def test_a_stop_revisited_at_another_altitude_pays_its_altitude_actions(tmp_path, fly):
    """A tour can stand over one xy twice at two altitudes. The second stop is
    already under the drone, and its vertical leg is flown and counted all the
    same: every action the sensing cost is on the budget."""
    one = fly(tmp_path / "one", max_steps=200,
               stops=[(0.0, 30.0)], target_xy=(0.0, 30.0))
    two = fly(tmp_path / "two", max_steps=200,
               stops=[(0.0, 30.0), (0.0, 30.0)], alts=[50.0, 40.0], target_xy=(0.0, 30.0))
    assert _stops_reached(two[2]) == 2
    assert two[1] - one[1] == round(10.0 / ALTITUDE_STEP_M)
    assert two[0].pose_xy == one[0].pose_xy


def test_the_replay_opens_at_the_start_pose_and_names_its_stops(tmp_path, fly):
    """The trajectory opens at the episode's own start, whichever axis is
    which, and the sidecar names every stop the replay walked."""
    state, steps, traj = fly(tmp_path, max_steps=200, stops=[(10.0, -20.0), (10.0, -40.0)],
                             target_xy=(10.0, -60.0), start=(10.0, -5.0))
    assert state.visited_xy[0] == (10.0, -5.0)
    assert traj["tour_fids"] == ["prior_0", "prior_1"]
    assert traj["tour_xy"] == [[10.0, -20.0], [10.0, -40.0]] and traj["tour_alts"] == [50.0, 50.0]
    assert _stops_reached(traj) == 2 and traj["commit_reached"] is True


def test_with_no_commit_the_commit_leg_is_neither_flown_nor_reached(tmp_path, fly):
    _state, steps, traj = fly(tmp_path, max_steps=200, stops=[(0.0, 20.0)], target_xy=None)
    assert traj["descent_xy"] is None and traj["commit_reached"] is False
    assert traj["walk_steps"] == steps and len(traj["leg_end_poses"]) == 1


def test_a_stop_exactly_one_tolerance_away_is_reached(tmp_path, fly):
    """Arrival is within the arrival tolerance, its edge included: a
    stop 2.5 m ahead needs no action and counts as reached."""
    tol = ARRIVAL_TOL_M
    state, steps, traj = fly(tmp_path, max_steps=200, stops=[(0.0, tol)], target_xy=(0.0, tol))
    assert (steps, _stops_reached(traj), traj["commit_reached"]) == (0, 1, True)


def test_a_budget_cut_says_so_in_the_log_and_a_whole_flight_does_not(tmp_path, fly, caplog):
    import logging

    from benchmarks.citynav.run import replay

    caplog.set_level(logging.WARNING, logger=replay.log.name)
    fly(tmp_path / "whole", max_steps=200, stops=[(0.0, 20.0)], target_xy=(0.0, 43.0))
    assert not [r for r in caplog.records if "replay budget" in r.getMessage()]
    fly(tmp_path / "cut", max_steps=10, stops=[(0.0, 60.0), (0.0, 120.0)], target_xy=(0.0, 200.0))
    said = [r.getMessage() for r in caplog.records]
    assert any(m.startswith("replay budget: the walk reached 0/2 stops") for m in said)
    assert any(m.startswith("replay budget: the commit leg ended") for m in said)
    caplog.clear()
    fly(tmp_path / "commit_cut", max_steps=8, stops=[], target_xy=(0.0, 100.0))
    said = [r.getMessage() for r in caplog.records]
    assert not any("the walk reached" in m for m in said)
    assert any(m.startswith("replay budget: the commit leg ended") for m in said)


def test_a_second_replay_into_one_attempt_rewrites_its_sidecar(tmp_path, fly):
    fly(tmp_path, max_steps=200, stops=[(0.0, 20.0)])
    _state, _steps, traj = fly(tmp_path, max_steps=200, stops=[(0.0, 30.0), (0.0, 40.0)])
    assert traj["tour_fids"] == ["prior_0", "prior_1"]


def test_a_trajectory_that_cannot_be_written_fails_the_replay(tmp_path, monkeypatch, replay_cfg):
    """Fig. 2, Fig. 3c and leg_accuracy read this file and refuse a root
    without it, so a write that fails raises rather than leaving the episode
    scored with no trajectory."""
    (tmp_path / "run" / "compliant_trajectory.json").mkdir(parents=True)
    with pytest.raises(IsADirectoryError):
        _replay_only(tmp_path, monkeypatch, replay_cfg)


def _replay_only(tmp_path, monkeypatch, cfg) -> int:
    """The replay of a one-stop tour into ``tmp_path``, the sidecar unread."""
    monkeypatch.setenv("SEARCH_COMPILE_WORKDIR", str(tmp_path))
    tour = SimpleNamespace(viewpoints=[SimpleNamespace(xy=(0.0, 20.0), altitude_m=50.0, fid="prior_0")])
    return synthesize_compliant_trajectory(
        cfg=cfg, state=_State(), episode=SimpleNamespace(episode_id="unit::0"),
        feature_tour=tour, start_pose_xyh=(0.0, 0.0, 0.0), start_alt=50.0,
    )


def test_the_trajectory_lands_whole_or_not_at_all(tmp_path, fly, monkeypatch):
    """Written to a temporary file and renamed into place: a write cut
    short leaves the last whole trajectory, never a truncated one."""
    fly(tmp_path, max_steps=200, stops=[(0.0, 20.0)])
    whole = (tmp_path / "run" / "compliant_trajectory.json").read_text()

    def disk_full(fd):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "fsync", disk_full)
    with pytest.raises(OSError):
        fly(tmp_path, max_steps=200, stops=[(0.0, 30.0)])
    monkeypatch.undo()
    assert (tmp_path / "run" / "compliant_trajectory.json").read_text() == whole
