"""The set-cover stop selection is a function of its input, not of the clock.

CP-SAT under a wall-clock limit returns whatever incumbent it holds when the
clock runs out, so a cover not proven optimal in time depends on machine
speed and load. The solve is bounded in deterministic time on one worker,
and its status (OPTIMAL or FEASIBLE) rides in the summary every stop's
``pose_picker_diag`` carries into ``tour.json``.
"""

from __future__ import annotations

import random

from ortools.sat.python import cp_model

from worlds.perception.viewpoint import ViewpointRequest
from worlds.perception.viewpoint.planner import plan_collective_tour


def _requests(seed: int, n: int) -> list[ViewpointRequest]:
    rng = random.Random(seed)
    return [
        ViewpointRequest(
            target_fid=f"f{i}",
            target_xy=(rng.uniform(-300, 300), rng.uniform(-300, 300)),
            altitude_hint_m=60.0,
            picker_knobs={"ortho_ground_z_m": 0.0, "collective_ortho_margin_m": 5.0},
        )
        for i in range(n)
    ]


def test_two_solves_pick_the_same_ordered_cover_and_record_the_status():
    reqs = _requests(3, 12)
    first, first_summary = plan_collective_tour(reqs, (0.0, 0.0))
    second, second_summary = plan_collective_tour(reqs, (0.0, 0.0))
    assert [c.pose_xy for c in first] == [c.pose_xy for c in second]
    assert first_summary == second_summary
    assert first_summary["solver"] == "cp_sat"
    assert first_summary["solver_status"] == "OPTIMAL"


def test_the_solve_has_no_wall_clock_limit(monkeypatch):
    seen = []
    real_solver = cp_model.CpSolver

    class RecordingSolver(real_solver):
        def solve(self, model, *args, **kwargs):
            seen.append(self.parameters)
            return super().solve(model, *args, **kwargs)

        Solve = solve

    monkeypatch.setattr(cp_model, "CpSolver", RecordingSolver)
    plan_collective_tour(_requests(4, 6), (0.0, 0.0))
    assert len(seen) == 1
    params = seen[0]
    assert params.max_time_in_seconds == float("inf")
    assert 0 < params.max_deterministic_time < float("inf")
    assert params.num_search_workers == 1
