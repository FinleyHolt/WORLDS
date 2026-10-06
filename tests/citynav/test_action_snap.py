"""The CityNav six-action contract and the discrete executor the replay flies.

The action deltas are the benchmark's contract, so they are pinned by value: a
drifted forward step changes what every budget buys. ``DiscreteFlightSimulator``
applies one pending action per step from the snap to the point last set.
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
    snap_to_actions,
)
from benchmarks.citynav.run.flight_model import DiscreteFlightSimulator


def test_action_snap_contract_constants():
    """The CityNav action-delta constants match the benchmark contract."""
    assert bench_snap.FORWARD_STEP_M == 5.0
    assert bench_snap.TURN_STEP_DEG == 30.0
    assert bench_snap.ALTITUDE_STEP_M == 2.0


def _fly(sim: DiscreteFlightSimulator) -> list[Pose]:
    poses = []
    while sim.has_pending_target():
        poses.append(sim.step())
    return poses


def test_an_aligned_leg_flies_one_forward_step_per_action():
    sim = DiscreteFlightSimulator(Pose(0.0, 0.0, 50.0, 0.0))
    sim.set_next_target((0.0, 30.0), altitude_m=50.0)
    poses = _fly(sim)
    assert [p.y for p in poses] == pytest.approx([5.0, 10.0, 15.0, 20.0, 25.0, 30.0])
    assert poses[-1].altitude_m == pytest.approx(50.0)


def test_a_leg_to_the_east_turns_three_times_before_its_first_step():
    actions, _ = snap_to_actions(Pose(0.0, 0.0, 50.0, 0.0), Pose(30.0, 0.0, 50.0, 0.0))
    assert actions[:3] == [CityNavAction.TURN_RIGHT] * 3
    assert CityNavAction.FORWARD in actions


def test_an_altitude_leg_descends_in_two_metre_steps():
    sim = DiscreteFlightSimulator(Pose(0.0, 0.0, 50.0, 0.0))
    sim.set_next_target((0.0, 0.0), altitude_m=44.0)
    assert [p.altitude_m for p in _fly(sim)] == pytest.approx([48.0, 46.0, 44.0])


def test_a_point_under_the_drone_queues_nothing():
    sim = DiscreteFlightSimulator(Pose(0.0, 0.0, 50.0, 0.0))
    sim.set_next_target((0.0, 0.0), altitude_m=50.0)
    assert not sim.has_pending_target()


def test_the_executor_is_deterministic():
    def collect():
        sim = DiscreteFlightSimulator(Pose(5.0, 10.0, 52.0, 30.0))
        sim.set_next_target((40.0, 60.0), altitude_m=52.0)
        return _fly(sim)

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
