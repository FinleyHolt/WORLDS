"""A reader restricted to another run's episodes covers exactly those episodes.

A control that flew a whole split reads beside an ablation only over the
episodes the ablation drew. The restriction lands on the pick, so every figure
a reader derives covers one set: the headline, the aborts, and the
shorter-budget column alike.
"""

from __future__ import annotations

import json
from pathlib import Path

from benchmarks.citynav.analysis import replay_at_budget, run_report
from benchmarks.citynav.analysis.replay import refly
from benchmarks.citynav.analysis.rows import scored_episode_ids
from worlds.bench.flight_model import FlightModelConfig
from worlds.bench.run_citynav import RunConfig


def _cfg() -> RunConfig:
    cfg = RunConfig()
    cfg.flight_model = FlightModelConfig()
    cfg.max_steps = 200
    cfg.altitude_m = 50.0
    cfg.descend_to_land = False
    cfg.landing_altitude_m = 5.0
    cfg.success_radius_m = 20.0
    return cfg


def _episode(root: Path, name: str, *, stop, commit, target, cfg) -> None:
    """One episode that re-flies to the pose its row records."""
    wd = root / f"citynav_20260101_000000_{name}"
    (wd / "run").mkdir(parents=True)
    (wd / "compile" / "turn_0000").mkdir(parents=True)
    traj = {
        "episode_id": name, "tour_fids": ["prior_0"], "tour_xy": [list(stop)],
        "tour_alts": [50.0], "descent_xy": list(commit), "max_steps": 200,
    }
    steps, state = refly(cfg, 200, traj, (0.0, 0.0), 50.0)
    pose = [float(state.pose_xy[0]), float(state.pose_xy[1])]
    (wd / "run" / "compliant_trajectory.json").write_text(json.dumps({**traj, "n_steps": steps}))
    (wd / "compile" / "turn_0000" / "tour.json").write_text(
        json.dumps({"start_xy": [0.0, 0.0], "altitude_m": 50.0})
    )
    hit = int(max(abs(pose[0] - target[0]), abs(pose[1] - target[1])) <= 20.0)
    row = {
        "episode_id": name, "map_name": "m", "description": "d", "status": "ok",
        "workdir": wd.name, "start_xy": [0.0, 0.0], "target_xy": list(target),
        "pred_xy": list(commit), "final_pos_xy": pose, "visited_xy": [],
        "flew": True, "commit_fid": "prior_0", "commit_path": "judge", "sr_pred": hit,
        "metrics": {"SR": hit, "OSR": hit, "spl_pos": 0.5, "steps_taken": steps,
                    "success_criterion": "ring", "scoring_basis": "final_pos_xy"},
    }
    with (root / "episodes.jsonl").open("a") as f:
        f.write(json.dumps(row) + "\n")


def test_both_readers_cover_exactly_the_episodes_restricted_to(tmp_path, capsys):
    cfg = _cfg()
    control = tmp_path / "control"
    control.mkdir()
    # Two episodes the arm also drew, and one only the control flew.
    _episode(control, "shared_hit", stop=(0.0, 30.0), commit=(0.0, 60.0), target=(0.0, 60.0), cfg=cfg)
    _episode(control, "shared_miss", stop=(0.0, 30.0), commit=(0.0, 60.0), target=(0.0, 900.0), cfg=cfg)
    _episode(control, "control_only", stop=(0.0, 30.0), commit=(0.0, 60.0), target=(0.0, 60.0), cfg=cfg)

    arm = tmp_path / "arm"
    arm.mkdir()
    _episode(arm, "shared_hit", stop=(0.0, 30.0), commit=(0.0, 60.0), target=(0.0, 60.0), cfg=cfg)
    _episode(arm, "shared_miss", stop=(0.0, 30.0), commit=(0.0, 60.0), target=(0.0, 900.0), cfg=cfg)

    only = scored_episode_ids(arm)
    assert only == {"shared_hit", "shared_miss"}

    # Vacuity floor: unrestricted, the control is three episodes at 2/3, so a
    # restriction that silently dropped everything or nothing would show here.
    whole = run_report.report(control)
    assert set(whole) == {"shared_hit", "shared_miss", "control_only"}
    assert sum(1 for m in whole.values() if m["SR"]) == 2

    restricted = run_report.report(control, only)
    assert set(restricted) == only
    assert sum(1 for m in restricted.values() if m["SR"]) == 1
    out = capsys.readouterr().out
    assert "restricted: 2 scored of the 2 episodes" in out
    # The read counters describe the ROOT. An episode outside the restriction
    # is not a replicate, and counting it as one reads as a duplicate-attempt
    # problem the run does not have.
    assert "replicates_discarded=0" in out and "attempts=3" in out

    everything = replay_at_budget.read(control, 200, cfg, 20.0, 0.5)
    assert everything["replayable"] == 3 and everything["sr_replayable"] == 2
    subset = replay_at_budget.read(control, 200, cfg, 20.0, 0.5, only=only)
    assert subset["selected"] == 2 and subset["replayable"] == 2 and subset["sr_replayable"] == 1


def test_the_documented_command_reads_the_full_run_over_an_arms_episodes(tmp_path, capsys):
    cfg = _cfg()
    full, arm = tmp_path / "full", tmp_path / "arm"
    full.mkdir()
    arm.mkdir()
    for name, target in (("shared_hit", (0.0, 60.0)), ("shared_miss", (0.0, 900.0)),
                         ("full_only", (0.0, 60.0))):
        _episode(full, name, stop=(0.0, 30.0), commit=(0.0, 60.0), target=target, cfg=cfg)
    for name, target in (("shared_hit", (0.0, 60.0)), ("shared_miss", (0.0, 900.0))):
        _episode(arm, name, stop=(0.0, 30.0), commit=(0.0, 60.0), target=target, cfg=cfg)

    assert run_report.main([str(full), "--episodes-of", str(arm)]) == 0
    out = capsys.readouterr().out
    assert f"over the 2 episodes {arm} scores" in out
    assert "restricted: 2 scored of the 2 episodes restricted to" in out
    assert "SR = 1/2 (50.0%)" in out
