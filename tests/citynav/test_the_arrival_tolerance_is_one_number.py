"""The snap and the replay share one arrival rule, and no config moves it.

The snap stops a leg within ``ARRIVAL_TOL_M`` of its target, or at the
action lattice's closest point to it, which is within ``ARRIVAL_BOUND_M``;
the replay counts a leg arrived within that bound. A tolerance a config set
for the replay alone, under the snap's, would score every arrived leg
unreached.
"""

from __future__ import annotations

import pytest
import yaml

from benchmarks.citynav.paths import REPO_ROOT
from benchmarks.citynav.run import config as run_config


def test_a_config_cannot_set_an_arrival_tolerance(tmp_path, isolated_env):
    data = yaml.safe_load((REPO_ROOT / "configs" / "citynav.yaml").read_text())
    data["flight_model"] = {"arrival_tol_m": 1.0}
    path = tmp_path / "tolerance.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(RuntimeError, match="flight_model"):
        run_config.load_config(str(path))


def _a_leg_the_lattice_ends_past_the_tolerance() -> tuple[float, float]:
    """A commit from the origin, heading north, that the snap can only end
    between ``ARRIVAL_TOL_M`` and the lattice's bound of it."""
    import math
    import random

    from benchmarks.citynav.run.action_snap import ARRIVAL_TOL_M, Pose, snap_to_actions

    rng = random.Random(1)
    while True:
        d, b = rng.uniform(20, 300), rng.uniform(0, 2 * math.pi)
        end = (d * math.sin(b), d * math.cos(b))
        _, reached = snap_to_actions(Pose(0, 0, 120, 0), Pose(end[0], end[1], 120, 0))
        if math.dist(end, (reached.x, reached.y)) > ARRIVAL_TOL_M:
            return end


def test_a_leg_the_lattice_ends_within_its_bound_is_reached(tmp_path, monkeypatch, replay_cfg):
    """The snap stops a leg within ``ARRIVAL_TOL_M``, or at the lattice's
    closest point, at most ``ARRIVAL_BOUND_M`` away; the replay counts
    either as arrived, so a leg with budget left never reads as cut."""
    import json
    import math
    from types import SimpleNamespace

    from benchmarks.citynav.run.action_snap import ARRIVAL_BOUND_M, ARRIVAL_TOL_M
    from benchmarks.citynav.run.replay import synthesize_compliant_trajectory

    commit = _a_leg_the_lattice_ends_past_the_tolerance()
    monkeypatch.setenv("SEARCH_COMPILE_WORKDIR", str(tmp_path))
    replay_cfg.max_steps = 200
    state = SimpleNamespace(pose_xy=(0.0, 0.0), altitude_m=120.0, heading_deg=0.0, visited_xy=[],
                            belief_snapshot=SimpleNamespace(confirmed_target_xy=commit))
    state.record_visit = lambda: state.visited_xy.append(state.pose_xy)
    steps = synthesize_compliant_trajectory(
        cfg=replay_cfg, state=state, episode=SimpleNamespace(episode_id="x"),
        feature_tour=SimpleNamespace(viewpoints=[]), start_pose_xyh=(0.0, 0.0, 0.0), start_alt=120.0)
    traj = json.loads((tmp_path / "run" / "compliant_trajectory.json").read_text())
    short = math.dist(state.pose_xy, commit)
    assert steps < 200 and ARRIVAL_TOL_M < short <= ARRIVAL_BOUND_M
    assert traj["commit_reached"] is True
