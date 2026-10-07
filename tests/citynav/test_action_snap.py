"""The CityNav six-action contract and the snap the replay flies.

The action deltas are the benchmark's contract, so they are pinned by value: a
drifted forward step changes what every budget buys. The replay applies the
snap's actions one per step (``apply_action``) from the pose it reached.
"""

from __future__ import annotations

import math
import random

import pytest

from benchmarks.citynav.run import action_snap as bench_snap
from benchmarks.citynav.run.action_snap import (
    FORWARD_STEP_M,
    CityNavAction,
    Pose,
    apply_action,
    snap_to_actions,
)


def test_action_snap_contract_constants():
    """The CityNav action-delta constants match the benchmark contract."""
    assert bench_snap.FORWARD_STEP_M == 5.0
    assert bench_snap.TURN_STEP_DEG == 30.0
    assert bench_snap.ALTITUDE_STEP_M == 2.0


def _fly(pose: Pose, xy: tuple[float, float], altitude_m: float) -> list[Pose]:
    """Every pose the snap from ``pose`` to ``xy`` at ``altitude_m`` flies through."""
    poses = []
    for action in snap_to_actions(pose, Pose(xy[0], xy[1], altitude_m, pose.heading_deg))[0]:
        pose = apply_action(pose, action)
        poses.append(pose)
    return poses


def test_an_aligned_leg_flies_one_forward_step_per_action():
    poses = _fly(Pose(0.0, 0.0, 50.0, 0.0), (0.0, 30.0), 50.0)
    assert [p.y for p in poses] == pytest.approx([5.0, 10.0, 15.0, 20.0, 25.0, 30.0])
    assert poses[-1].altitude_m == pytest.approx(50.0)


def test_a_leg_to_the_east_turns_three_times_before_its_first_step():
    actions, _ = snap_to_actions(Pose(0.0, 0.0, 50.0, 0.0), Pose(30.0, 0.0, 50.0, 0.0))
    assert actions[:3] == [CityNavAction.TURN_RIGHT] * 3
    assert CityNavAction.FORWARD in actions


def test_an_altitude_leg_descends_in_two_metre_steps():
    assert [p.altitude_m for p in _fly(Pose(0.0, 0.0, 50.0, 0.0), (0.0, 0.0), 44.0)] == pytest.approx([48.0, 46.0, 44.0])


def test_a_point_under_the_drone_queues_nothing():
    assert _fly(Pose(0.0, 0.0, 50.0, 0.0), (0.0, 0.0), 50.0) == []


def test_the_executor_is_deterministic():
    def collect():
        return _fly(Pose(5.0, 10.0, 52.0, 30.0), (40.0, 60.0), 52.0)

    assert collect() == collect()


def test_a_leg_the_turn_cannot_align_ends_instead_of_pacing_over_the_target():
    """An exact diagonal from a cardinal heading: the walk stops once a
    forward step would not shorten the leg, so it never paces over the
    target until the runaway guard."""
    actions, reached = snap_to_actions(Pose(0.0, 0.0, 100.0, 0.0), Pose(-52.8, -52.8, 100.0, 0.0))
    assert len(actions) < 60
    assert math.hypot(reached.x + 52.8, reached.y + 52.8) < FORWARD_STEP_M
    rng = random.Random(7)
    worst = 0
    for _ in range(2000):
        end = Pose(rng.uniform(-200, 200), rng.uniform(-200, 200), 100.0, 0.0)
        acts, _ = snap_to_actions(Pose(0.0, 0.0, 100.0, rng.choice(range(0, 360, 30))), end)
        worst = max(worst, len(acts))
    assert worst < 150, worst
