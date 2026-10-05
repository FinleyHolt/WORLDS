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
from types import SimpleNamespace

from worlds.bench.action_snap import ALTITUDE_STEP_M
from worlds.bench.flight_model import FlightModelConfig
from worlds.bench.run_citynav import RunConfig, _synthesize_compliant_trajectory

SIDECAR_KEYS = {
    "episode_id", "tour_fids", "tour_xy", "tour_alts", "descent_xy",
    "n_steps", "pred_xy", "max_steps", "stops_reached", "commit_reached",
    "walk_steps", "leg_end_poses",
}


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


def _cfg(max_steps: int) -> RunConfig:
    cfg = RunConfig()
    cfg.flight_model = FlightModelConfig()
    cfg.max_steps = max_steps
    cfg.altitude_m = 50.0
    cfg.descend_to_land = False
    cfg.landing_altitude_m = 5.0
    return cfg


def _fly(tmp_path, monkeypatch, *, max_steps, stops, target_xy=(100.0, 0.0), alts=None):
    monkeypatch.setenv("SEARCH_COMPILE_WORKDIR", str(tmp_path))
    state = _State(target_xy)
    alts = alts or [50.0] * len(stops)
    tour = SimpleNamespace(viewpoints=[
        SimpleNamespace(xy=xy, altitude_m=alt, fid=f"prior_{i}")
        for i, (xy, alt) in enumerate(zip(stops, alts))
    ])
    steps = _synthesize_compliant_trajectory(
        cfg=_cfg(max_steps),
        state=state,
        episode=SimpleNamespace(episode_id="unit::0"),
        feature_tour=tour,
        start_pose_xyh=(0.0, 0.0, 0.0),
        start_alt=50.0,
    )
    traj = json.loads((tmp_path / "run" / "compliant_trajectory.json").read_text())
    return state, steps, traj


def test_the_scored_pose_is_the_pose_the_drone_reached(tmp_path, monkeypatch):
    """One action of budget cannot reach a commit 100 m away. The honest final
    pose is what the record carries -- never the committed centroid."""
    state, _steps, traj = _fly(tmp_path, monkeypatch, max_steps=1, stops=[])
    assert tuple(traj["pred_xy"]) == state.pose_xy
    assert traj["pred_xy"] != traj["descent_xy"]
    assert traj["commit_reached"] is False
    assert math.hypot(*state.pose_xy) < 100.0


def test_a_long_tour_spends_the_budget_walking(tmp_path, monkeypatch):
    """Nine stops at 5 m per forward action is far more walking than 60
    actions buys. The drone ends mid-walk, short of the stops it never reached
    and short of the commit; nothing is dropped to pay for the commit leg."""
    tol = FlightModelConfig().arrival_tol_m
    stops = [(0.0, 60.0 * (i + 1)) for i in range(9)]
    state, steps, traj = _fly(
        tmp_path, monkeypatch, max_steps=60, stops=stops, target_xy=(0.0, 40.0)
    )
    assert 0 < traj["stops_reached"] < len(stops)
    assert traj["commit_reached"] is False
    assert math.dist(state.pose_xy, (0.0, 40.0)) > tol
    assert steps <= 60


def test_a_short_tour_reaches_every_stop_and_the_commit(tmp_path, monkeypatch):
    """One stop and a commit well inside the budget: every stop is reached,
    the commit leg arrives, and the drone stands within one tolerance of the
    commit. Vacuity floor: the sidecar carries exactly the keys a reader may
    depend on."""
    tol = FlightModelConfig().arrival_tol_m
    stops = [(0.0, 20.0)]
    state, steps, traj = _fly(
        tmp_path, monkeypatch, max_steps=100, stops=stops, target_xy=(0.0, 43.0)
    )
    assert traj["stops_reached"] == len(stops)
    assert traj["commit_reached"] is True
    assert math.dist(state.pose_xy, (0.0, 43.0)) <= tol
    assert steps == traj["n_steps"] <= 100
    assert set(traj) == SIDECAR_KEYS
    # The walk's share of the budget, and where each leg ended: the stop,
    # then the commit leg at the scored pose.
    assert 0 < traj["walk_steps"] < traj["n_steps"]
    assert len(traj["leg_end_poses"]) == 2
    assert traj["leg_end_poses"][-1][:2] == traj["pred_xy"]


def test_the_final_approach_aims_at_the_commit(tmp_path, monkeypatch):
    """Upstream's executor steers at the goal itself and stops within reach
    of it (``gsamllavanav/evaluate.py::move`` over
    ``teacher/algorithm/lookahead.py``). The snap already stops at the 5 m
    lattice point nearest the aim, so a commit 96 m north ends at 95 m, 1 m
    short; aiming one tolerance past it flew on to 100 m, 4 m long."""
    state, _steps, traj = _fly(
        tmp_path, monkeypatch, max_steps=200, stops=[], target_xy=(0.0, 96.0)
    )
    assert abs(state.pose_xy[1] - 95.0) < 1e-6
    assert traj["commit_reached"] is True


def test_a_stop_revisited_at_another_altitude_pays_its_altitude_actions(tmp_path, monkeypatch):
    """A tour can stand over one xy twice at two altitudes. The second stop is
    already under the drone, and its vertical leg is flown and counted all the
    same: every action the sensing cost is on the budget."""
    one = _fly(tmp_path / "one", monkeypatch, max_steps=200,
               stops=[(0.0, 30.0)], target_xy=(0.0, 30.0))
    two = _fly(tmp_path / "two", monkeypatch, max_steps=200,
               stops=[(0.0, 30.0), (0.0, 30.0)], alts=[50.0, 40.0], target_xy=(0.0, 30.0))
    assert two[2]["stops_reached"] == 2
    assert two[1] - one[1] == round(10.0 / ALTITUDE_STEP_M)
    assert two[0].pose_xy == one[0].pose_xy
