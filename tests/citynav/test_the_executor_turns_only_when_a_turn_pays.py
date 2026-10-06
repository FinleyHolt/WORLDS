"""The discrete executor turns when the next 30-degree heading points closer.

Upstream's executor (``gsamllavanav/teacher/algorithm/lookahead.py``) turns
only past 30 degrees of bearing error. A snap that turns at 15, half the turn
step, has no dead band: one forward step past the tolerance flips the error
to the other side and the drone alternates turn, forward, turn, forward to
the stop. These pin the leg's action count, where every leg ends, and that a
budget cut is a prefix of the unbounded flight.
"""

from __future__ import annotations

import math
import random

from benchmarks.citynav.analysis.replay import refly
from benchmarks.citynav.run.action_snap import (
    NEAR_M,
    CityNavAction,
    Pose,
    apply_action,
    snap_to_actions,
)

#: The farthest a leg can end from its target: within the arrival tolerance
#: along a heading up to 15 degrees off the bearing.
ARRIVAL_BOUND_M = 2.5 / math.cos(math.radians(15.0))
TURNS = (CityNavAction.TURN_LEFT, CityNavAction.TURN_RIGHT)


def test_a_long_leg_ten_degrees_off_heading_turns_once():
    bearing = math.radians(10.0)
    end = Pose(200 * math.sin(bearing), 200 * math.cos(bearing), 120.0, 0.0)
    actions, _ = snap_to_actions(Pose(0.0, 0.0, 120.0, 0.0), end)
    turns = sum(a in TURNS for a in actions)
    assert turns <= 1, f"{turns} turns in {len(actions)} actions"


def _random_leg(rng: random.Random) -> tuple[Pose, Pose]:
    heading = rng.uniform(0, 360) if rng.random() < 0.5 else rng.choice([0, 30, 60, 90, 180, 270])
    start = Pose(rng.uniform(-50, 50), rng.uniform(-50, 50), 120.0, heading)
    end = Pose(rng.uniform(-300, 300), rng.uniform(-300, 300),
               120.0 + rng.choice([0, 0, 2, -4, 7.3]), 0.0)
    return start, end


def _cruise_turns(start: Pose, end: Pose, actions: list[CityNavAction]) -> int:
    """Turns taken after the leg's first forward step and farther than
    ``NEAR_M`` from its target: the leg in cruise."""
    pose, moved, turns = start, False, 0
    for action in actions:
        far = math.hypot(end.x - pose.x, end.y - pose.y) > NEAR_M
        turns += action in TURNS and moved and far
        moved = moved or action is CityNavAction.FORWARD
        pose = apply_action(pose, action)
    return turns


def test_every_leg_ends_within_the_arrival_bound_and_turns_at_most_once_in_cruise():
    rng = random.Random(0)
    for _ in range(3000):
        start, end = _random_leg(rng)
        actions, reached = snap_to_actions(start, end)
        assert math.hypot(end.x - reached.x, end.y - reached.y) <= ARRIVAL_BOUND_M + 1e-9
        assert abs(reached.altitude_m - end.altitude_m) <= 1.0 + 1e-9
        assert _cruise_turns(start, end, actions) <= 1, (start, end)


def test_a_budget_cut_is_a_prefix_of_the_whole_flight(replay_cfg):
    rng = random.Random(1)
    for seed in range(400):
        n = rng.randint(1, 8)
        traj = {
            "tour_xy": [(rng.uniform(0, 400), rng.uniform(0, 400)) for _ in range(n)],
            "tour_alts": [round(rng.uniform(100, 150) / 2) * 2 for _ in range(n)],
            "tour_fids": [f"s{i}" for i in range(n)],
            "descent_xy": (rng.uniform(0, 400), rng.uniform(0, 400)) if seed % 5 else None,
            "start_xy": [rng.uniform(0, 400), rng.uniform(0, 400)],
            "start_alt_m": rng.uniform(100, 150),
            "start_heading_deg": rng.uniform(0, 360),
        }
        _, whole = refly(replay_cfg, 100_000, traj)
        for budget in (1, 7, 50, 100, 200):
            steps, cut = refly(replay_cfg, budget, traj)
            assert steps == min(budget, len(whole.visited_xy) - 1)
            assert cut.visited_xy == whole.visited_xy[: steps + 1]
            assert cut.pose_xy == whole.visited_xy[steps]
