"""CityNav six-action snap integration tests.

``DiscreteFlightSimulator`` yields one CityNav action per tick and updates the
pose deterministically. The action deltas are the benchmark's contract, so they
are pinned by value: a drifted forward step changes what every budget buys.
"""

from __future__ import annotations

import math

import pytest

from worlds.bench import action_snap as bench_snap
from worlds.bench.flight_model import (
    DiscreteFlightSimulator,
    FlightModelConfig,
)

ALLOWED_ACTIONS = {
    "move_forward",
    "turn_left",
    "turn_right",
    "ascend",
    "descend",
    "stop",
}


def test_action_snap_contract_constants():
    """The CityNav action-delta constants match the benchmark contract."""
    assert bench_snap.FORWARD_STEP_M == 5.0
    assert bench_snap.TURN_STEP_DEG == 30.0
    assert bench_snap.ALTITUDE_STEP_M == 2.0


def test_discrete_sim_emits_one_action_per_tick():
    cfg = FlightModelConfig(camera_hz=5.0)
    sim = DiscreteFlightSimulator(
        waypoints=[],
        cfg=cfg,
        start_pose=(0.0, 0.0, 0.0),
        start_altitude_m=50.0,
    )
    sim.set_next_target((0.0, 30.0))
    poses = []
    for _ in range(20):
        try:
            poses.append(next(sim))
        except StopIteration:
            break

    actions = [p.action for p in poses if p.action != "stop"]
    assert actions, "snap should emit at least one action"
    assert all(a in ALLOWED_ACTIONS for a in actions)
    # 30 m due-north hop, drone already aligned: should be six forward
    # steps (5 m each) covering 30 m, then stops.
    forwards = [p for p in poses if p.action == "move_forward"]
    assert len(forwards) == 6
    final = poses[-1]
    assert final.y == pytest.approx(30.0, abs=1e-6)
    assert final.altitude_m == pytest.approx(50.0)


def test_discrete_sim_turn_then_forward():
    cfg = FlightModelConfig()
    sim = DiscreteFlightSimulator(
        waypoints=[],
        cfg=cfg,
        start_pose=(0.0, 0.0, 0.0),
        start_altitude_m=50.0,
    )
    sim.set_next_target((30.0, 0.0))  # 30 m due east, drone faces north
    seq = []
    for _ in range(20):
        try:
            seq.append(next(sim).action)
        except StopIteration:
            break
    # Three turn_right 30 deg actions to face east (90 deg), then
    # forward steps until xy reaches the target.
    assert seq[:3] == ["turn_right", "turn_right", "turn_right"]
    assert "move_forward" in seq
    assert all(a in ALLOWED_ACTIONS for a in seq)


def test_discrete_sim_altitude_change_via_descent():
    cfg = FlightModelConfig()
    sim = DiscreteFlightSimulator(
        waypoints=[],
        cfg=cfg,
        start_pose=(0.0, 0.0, 0.0),
        start_altitude_m=50.0,
    )
    sim.set_next_target((0.0, 0.0), altitude_m=44.0)
    seq = []
    while sim.has_pending_target():
        seq.append(next(sim).action)
    assert seq == ["descend", "descend", "descend"]
    final = sim._pose  # state after the queue drained
    assert final.altitude_m == pytest.approx(44.0)


def test_discrete_sim_hover_emits_stop():
    cfg = FlightModelConfig()
    sim = DiscreteFlightSimulator(
        waypoints=[],
        cfg=cfg,
        start_pose=(0.0, 0.0, 0.0),
        start_altitude_m=50.0,
    )
    sim.set_next_target((0.0, 0.0))  # no movement needed
    for _ in range(3):
        pose = next(sim)
        assert pose.action == "stop"
        assert pose.x == 0.0
        assert pose.y == 0.0


def test_discrete_sim_determinism():
    cfg = FlightModelConfig()

    def collect():
        sim = DiscreteFlightSimulator(
            waypoints=[],
            cfg=cfg,
            start_pose=(5.0, 10.0, 30.0),
            start_altitude_m=52.0,
        )
        sim.set_next_target((40.0, 60.0))
        out = []
        for _ in range(40):
            try:
                p = next(sim)
                out.append((p.x, p.y, p.altitude_m, p.heading_deg, p.action))
            except StopIteration:
                break
        return out

    assert collect() == collect()


def test_a_leg_the_turn_cannot_align_ends_instead_of_pacing_over_the_target():
    """An exact diagonal from a cardinal heading used to pace over the target
    until the 1,024-action guard, and the replay then burned the budget on
    that one leg. The walk stops once a forward step would not shorten it."""
    import random

    from worlds.bench.action_snap import FORWARD_STEP_M, Pose, snap_to_actions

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
