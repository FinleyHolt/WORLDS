"""The rescore re-flies a run's tour and commit and scores the pose it reaches.

An episode whose recorded replay dropped stops to fly its commit is re-scored
mid-walk; one the recorded replay walked in full reproduces exactly; the new
root reads through the canonical readers under this tree's commit.
"""

from __future__ import annotations

import json
from pathlib import Path

from benchmarks.citynav.analysis import rescore_replay
from benchmarks.citynav.analysis.replay_at_budget import _refly
from benchmarks.citynav.analysis.rows import load_attempts
from benchmarks.citynav.run_manifest import REPLAY_METHOD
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


def _episode(root: Path, name: str, *, stops, commit, max_steps, final_pos, steps, visited=(),
             descent=True, sidecar=True, commit_path="judge"):
    wd = root / f"citynav_20260101_000000_{name}"
    (wd / "run").mkdir(parents=True)
    (wd / "compile" / "turn_0000").mkdir(parents=True)
    traj = {
        "episode_id": name, "tour_fids": [f"prior_{i}" for i in range(len(stops))],
        "tour_xy": [list(s) for s in stops], "tour_alts": [50.0] * len(stops),
        "descent_xy": list(commit) if descent else None, "n_steps": steps,
        "pred_xy": list(final_pos),
        "max_steps": max_steps,
    }
    if sidecar:
        (wd / "run" / "compliant_trajectory.json").write_text(json.dumps(traj))
    (wd / "compile" / "turn_0000" / "tour.json").write_text(
        json.dumps({"start_xy": [0.0, 0.0], "altitude_m": 50.0})
    )
    row = {
        "episode_id": name, "map_name": "m", "description": "d", "status": "ok",
        "workdir": wd.name, "start_xy": [0.0, 0.0], "target_xy": list(commit),
        "pred_xy": list(commit), "final_pos_xy": list(final_pos),
        "visited_xy": [list(p) for p in visited],
        "flew": True, "commit_fid": "prior_0", "commit_path": commit_path, "sr_pred": 1,
        "metrics": {"SR": 1, "steps_taken": steps, "success_criterion": "ring",
                    "scoring_basis": "final_pos_xy", "referent_bucket": "x"},
    }
    with (root / "episodes.jsonl").open("a") as f:
        f.write(json.dumps(row) + "\n")
    return traj


def test_a_dropped_stop_walk_is_rescored_mid_walk_and_a_full_walk_reproduces(tmp_path):
    cfg = _cfg()
    root = tmp_path / "run"
    root.mkdir()
    (root / "run_manifest.json").write_text(json.dumps({
        "run_id": "run", "git_commit": "0ld0000000", "git_dirty": False,
        "method": {"replay_reserve": True, "policy": "worlds"},
    }))
    # Nine stops 60 m apart is far more walking than 60 actions buys. The
    # recorded replay dropped the tail and flew to the commit at (0, 40),
    # landing one tolerance past it as the approach does: its track reaches
    # the first stop and no other.
    _episode(root, "dropped", stops=[(0.0, 60.0 * (i + 1)) for i in range(9)],
             commit=(0.0, 40.0), max_steps=60, final_pos=(0.0, 37.5), steps=30,
             visited=[(0.0, 60.0), (0.0, 37.5)])
    # One stop and a commit inside the budget: the recorded replay walked it
    # all, so the record is what this tree's replay produces.
    full = {"tour_xy": [[0.0, 30.0]], "tour_alts": [50.0], "tour_fids": ["prior_0"],
            "descent_xy": [0.0, 60.0]}
    steps, state = _refly(cfg, 200, full, (0.0, 0.0), 50.0)
    _episode(root, "walked", stops=[(0.0, 30.0)], commit=(0.0, 60.0), max_steps=200,
             final_pos=tuple(state.pose_xy), steps=steps, visited=state.visited_xy)

    # The Judge was forced to this commit after the replay ran: the sidecar
    # has no descent point, the row has the commit, and the walk ended at the
    # stop. The commit is the row's predicted goal and stays so.
    _episode(root, "forced", stops=[(0.0, 30.0)], commit=(0.0, 90.0), max_steps=200,
             final_pos=(0.0, 30.0), steps=6, visited=[(0.0, 30.0)], descent=False)

    out = tmp_path / "rescored" / "run"
    counts = rescore_replay.rescore(root, out, cfg, max_mismatch=0.0)
    assert counts["replayed"] == 3 and counts["stops_dropped"] == 1
    assert counts["reproduced"] == 2 and counts["mismatch"] == 0
    assert counts["sr_run"] == 3 and counts["sr_here"] == 1

    picked, _ = load_attempts(out)
    dropped, walked, forced = picked["dropped"].row, picked["walked"].row, picked["forced"].row
    assert forced["pred_xy"] == [0.0, 90.0] and forced["sr_pred"] == 1
    assert forced["metrics"]["SR"] == 0 and forced["final_pos_xy"][1] < 40.0
    # Sixty actions of walking end the drone far up the tour, never at (0, 40).
    assert dropped["metrics"]["SR"] == 0 and dropped["final_pos_xy"][1] > 200.0
    assert dropped["metrics"]["steps_taken"] <= 60 and dropped["flew"] is True
    assert dropped["pred_xy"] == [0.0, 40.0] and dropped["sr_pred"] == 1
    assert len(dropped["visited_xy"]) == dropped["metrics"]["steps_taken"]
    assert walked["metrics"]["SR"] == 1 and walked["metrics"]["steps_taken"] == steps
    # Carried keys survive; the readers find the run's artifacts through the link.
    assert dropped["metrics"]["referent_bucket"] == "x" and dropped["commit_fid"] == "prior_0"
    assert (out / dropped["workdir"] / "run" / "compliant_trajectory.json").is_file()

    manifest = json.loads((out / "run_manifest.json").read_text())
    assert manifest["git_commit"] != "0ld0000000" and len(manifest["git_commit"]) == 40
    assert manifest["rescored_from"]["git_commit"] == "0ld0000000"
    assert "replay_reserve" not in manifest["method"]
    assert manifest["method"]["policy"] == "worlds"
    assert all(manifest["method"][k] == v for k, v in REPLAY_METHOD.items())


def test_a_full_walk_that_does_not_reproduce_is_refused_at_zero_tolerance(tmp_path):
    cfg = _cfg()
    root = tmp_path / "run"
    root.mkdir()
    (root / "run_manifest.json").write_text(json.dumps({"run_id": "run", "git_commit": "0ld0000000", "method": {}}))
    # The track passed the one stop, so the walk was complete; the pose it
    # ends on is not one this tree's replay reaches.
    _episode(root, "drifted", stops=[(0.0, 30.0)], commit=(0.0, 60.0), max_steps=200,
             final_pos=(500.0, 500.0), steps=3, visited=[(0.0, 30.0), (500.0, 500.0)])
    try:
        rescore_replay.rescore(root, tmp_path / "out", cfg, max_mismatch=0.0)
    except SystemExit as exc:
        assert "do not land on their recorded pose" in str(exc)
    else:
        raise AssertionError("a drifted full walk must be refused")
    assert not (tmp_path / "out").exists()


def test_a_row_that_flew_without_a_replay_artifact_refuses(tmp_path):
    """Carrying it would land a reserve-era score inside a column the tables
    present as one replay's, and every table would still render.

    A pre-flight abort is the honest carry: it committed through no path and
    never flew, so there is nothing to re-fly and nothing mixed.
    """
    cfg = _cfg()
    root = tmp_path / "run"
    root.mkdir()
    (root / "run_manifest.json").write_text(json.dumps({"run_id": "run", "git_commit": "0ld0000000", "method": {}}))
    _episode(root, "flown_no_artifact", stops=[(0.0, 30.0)], commit=(0.0, 60.0), max_steps=200,
             final_pos=(0.0, 60.0), steps=13, sidecar=False)
    _episode(root, "preflight_abort", stops=[(0.0, 30.0)], commit=(0.0, 60.0), max_steps=200,
             final_pos=(0.0, 0.0), steps=0, sidecar=False, commit_path="none")

    try:
        rescore_replay.rescore(root, tmp_path / "out", cfg)
    except SystemExit as exc:
        assert "flown_no_artifact" in str(exc)
        # The abort is not the complaint: it never flew.
        assert "preflight_abort" not in str(exc)
        assert "1 episodes FLEW but carry no replay artifact" in str(exc)
    else:
        raise AssertionError("a flown row with no replay artifact must refuse")
    assert not (tmp_path / "out").exists()

    # Deliberate, and the root says what it is made of.
    counts = rescore_replay.rescore(root, tmp_path / "out", cfg, carry_unreplayable=True)
    assert counts["carried_unreplayable"] == 1 and counts["carried_aborts"] == 1
    manifest = json.loads((tmp_path / "out" / "run_manifest.json").read_text())
    assert manifest["rescored_counts"]["carried_unreplayable"] == 1
    assert manifest["rescored_counts"]["replayed"] == 0
