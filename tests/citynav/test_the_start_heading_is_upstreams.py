"""An episode starts facing the way upstream CityNav starts it, and the turn to its first stop costs actions.

Upstream reads the start pose off the split row's ``trajectory[0]``
(``gsamllavanav/dataset/mturk_trajectory.py``): ``[x, y, z, yaw, pitch]``,
or ``[x, y, z, dx, dy, dz]`` whose yaw is ``atan2(dy, dx)``; yaw is radians
counter-clockwise from east, and its executor turns 30 degrees an action
(``gsamllavanav/actions.py``). Every episode here started facing north,
whatever the row said, so a first stop behind the drone cost no turn the
benchmark charges. The start heading is now the row's, for WORLDS and both
baselines alike, in this tree's convention (degrees clockwise from north).
It is the executor's: the compile and the sweep still work north-up, as every
frame a model reads is, so what the method reads is unchanged. Vacuity
floor: the east-facing start spends the turns upstream's lookahead executor
would before its first move, and the north-facing one none.
"""

from __future__ import annotations

import json
import math
import sys
import types
from types import SimpleNamespace

import pytest

import baselines.seam as seam
from baselines.seam import BaselineResult, run_baseline_episode
from benchmarks.citynav.analysis.replay import load_trajectory, refly
from benchmarks.citynav.dataset import parse_episode
from benchmarks.citynav.run import episode_runner
from worlds.perception.concepts import ReasonerUnionConceptProvider
from worlds.search import SearchLoop

#: The first stop, 60 m out at 100 degrees counter-clockwise from east: ten
#: degrees west of north, behind and to the left of an east-facing drone.
STOP_ANGLE = math.radians(100.0)
STOP = (60.0 * math.cos(STOP_ANGLE), 60.0 * math.sin(STOP_ANGLE))
EAST, NORTH = 0.0, math.pi / 2


def _upstream_turns_before_moving(yaw: float, start: tuple[float, float], goal: tuple[float, float]) -> int:
    """Upstream's executor toward one goal (``evaluate.move`` over
    ``teacher/algorithm/lookahead.py::lookahead_discrete_action``), counted
    until it first moves: turn left past +30 degrees, right past -30."""
    turns = 0
    while True:
        d_yaw = (math.atan2(goal[1] - start[1], goal[0] - start[0]) - yaw + math.pi) % (2 * math.pi) - math.pi
        if d_yaw > math.pi / 6:
            yaw += math.pi / 6
        elif d_yaw < -math.pi / 6:
            yaw -= math.pi / 6
        else:
            return turns
        turns += 1


def _row(citynav_row, yaw: float, *, as_vector: bool = False) -> dict:
    row = citynav_row(target=(0.0, 100.0))
    x, y, z = row["trajectory"][0][:3]
    row["trajectory"] = [[x, y, z, math.cos(yaw), math.sin(yaw), 0.0] if as_vector
                         else [x, y, z, yaw, 0.0]]
    return row


@pytest.mark.parametrize("pose, heading", [
    ([0.0, 0.0, 120.0, EAST, 0.0], 90.0),
    ([0.0, 0.0, 120.0, NORTH, -0.3], 0.0),
    ([0.0, 0.0, 120.0, math.pi, 0.0], 270.0),
    ([0.0, 0.0, 120.0, 0.0, -1.0, 0.0], 180.0),  # a direction vector, due south
    ([0.0, 0.0, 120.0], None),  # a local mission set's launch point: no heading
])
def test_the_row_start_yaw_is_read_as_upstream_reads_it(citynav_row, pose, heading):
    row = citynav_row()
    row["trajectory"] = [pose]
    got = parse_episode(row, row_index=0).start_heading_deg
    assert got == (pytest.approx(heading) if heading is not None else None)


def test_a_start_pose_of_another_length_is_refused(citynav_row):
    row = citynav_row()
    row["trajectory"] = [[0.0, 0.0, 120.0, 0.0]]
    with pytest.raises(ValueError, match="trajectory"):
        parse_episode(row, row_index=0)


def test_upstreams_executor_turns_before_this_stop_from_east_and_not_from_north():
    assert _upstream_turns_before_moving(EAST, (0.0, 0.0), STOP) == 3
    assert _upstream_turns_before_moving(NORTH, (0.0, 0.0), STOP) == 0


@pytest.fixture
def fly_worlds(tmp_path, monkeypatch, stub_block, replay_cfg, write_tour, citynav_row):
    """The headline arm's replay of a one-stop tour, from a start facing ``yaw``."""

    def run(yaw: float, name: str, **row_kw) -> dict:
        workdir = write_tour(tmp_path / f"citynav_20260101_000000_{name}", [STOP])
        stub_block()

        def compile_north_up(self, **kw):
            assert kw["heading_deg"] == 0.0  # the model reads the world north-up

        monkeypatch.setattr(SearchLoop, "update_compile", compile_north_up)
        monkeypatch.setattr(SearchLoop, "judge_tour_end", lambda self, **kw: None)
        replay_cfg.perception_resume_mask_cache = False
        row, infra = episode_runner.run_episode(
            _row(citynav_row, yaw, **row_kw), replay_cfg, {"birmingham_block_1": [{}]},
            SimpleNamespace(workdir=None), tmp_path, workdir=workdir,
        )
        assert infra is None and row["status"] == "ok"
        return row

    run.root = tmp_path
    return run


@pytest.mark.parametrize("as_vector", [False, True], ids=["yaw", "direction_vector"])
def test_the_headline_arm_pays_upstreams_turns_to_its_first_stop(fly_worlds, as_vector):
    east = fly_worlds(EAST, "east", as_vector=as_vector)
    north = fly_worlds(NORTH, "north", as_vector=as_vector)
    turns = _upstream_turns_before_moving(EAST, (0.0, 0.0), STOP)
    assert east["metrics"]["steps_taken"] - north["metrics"]["steps_taken"] == turns
    # Turning costs actions and moves nothing: the drone holds the start for them.
    assert east["visited_xy"][: turns + 1] == [[0.0, 0.0]] * (turns + 1)
    assert north["visited_xy"][1] != [0.0, 0.0]
    # The replay's record says where it started facing, for a re-fly.
    flown = json.loads((fly_worlds.root / east["workdir"] / "run" / "compliant_trajectory.json").read_text())
    assert flown["start_heading_deg"] == pytest.approx(90.0)


def _baseline_row(tmp_path, monkeypatch, replay_cfg, citynav_row, yaw: float, name: str):
    workdir = tmp_path / name
    workdir.mkdir()
    monkeypatch.setenv("SEARCH_COMPILE_WORKDIR", str(workdir))
    monkeypatch.setattr(seam, "make_perception", lambda cfg: SimpleNamespace(
        concept_provider=ReasonerUnionConceptProvider(),
        detect=lambda obs, pose_xy, instruction_hint=None: [],
    ))
    harnesses = []

    def policy(harness):
        harnesses.append(harness)
        return BaselineResult(stops=[(STOP, 50.0)], commit_xy=STOP, commit_label="stub_object",
                              commit_tier="stub:tier")

    pkg = types.ModuleType("baselines.stub")
    pkg.__path__ = []
    mod = types.ModuleType("baselines.stub.policy")
    mod.run_episode = policy
    monkeypatch.setitem(sys.modules, "baselines.stub", pkg)
    monkeypatch.setitem(sys.modules, "baselines.stub.policy", mod)
    replay_cfg.policy = "stub"
    assets = SimpleNamespace(
        bounds=SimpleNamespace(x_min=-500.0, y_min=-500.0, x_max=500.0, y_max=500.0),
        cell_size_m=2.0, grid_shape=(500, 500), base_features={"prior": []},
    )
    rec = run_baseline_episode(
        cfg=replay_cfg, episode=parse_episode(_row(citynav_row, yaw), row_index=0), assets=assets,
        graph=SimpleNamespace(nodes={}), start_alt_m=50.0, ground_z_m=0.0,
    )
    return rec, harnesses[0]


def test_a_baseline_prices_and_flies_the_same_turns(tmp_path, monkeypatch, replay_cfg, citynav_row):
    east, east_harness = _baseline_row(tmp_path, monkeypatch, replay_cfg, citynav_row, EAST, "east")
    north, north_harness = _baseline_row(tmp_path, monkeypatch, replay_cfg, citynav_row, NORTH, "north")
    turns = _upstream_turns_before_moving(EAST, (0.0, 0.0), STOP)
    assert east_harness.budget.pose.heading_deg == pytest.approx(90.0)
    assert east["metrics"]["steps_taken"] - north["metrics"]["steps_taken"] == turns


def test_a_reader_re_flies_the_episode_from_its_recorded_heading(fly_worlds, replay_cfg):
    """replay_at_budget checks each episode reproduces at the run's own budget
    before it re-flies at another; a re-fly that started north would miss every
    episode that did not, and the reader would refuse the run."""
    east = fly_worlds(EAST, "east_refly")
    traj = load_trajectory(fly_worlds.root, east["workdir"])
    steps, state = refly(replay_cfg, int(traj["max_steps"]), traj)
    assert steps == east["metrics"]["steps_taken"]
    assert math.dist(state.pose_xy, east["final_pos_xy"]) < 1e-6
