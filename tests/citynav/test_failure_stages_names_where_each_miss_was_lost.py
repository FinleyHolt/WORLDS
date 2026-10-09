"""failure_stages gives every scored episode one stage: success, or where the miss was lost.

In order: a crash; a pre-takeoff abort; a flown episode that committed
nothing; with the committed point inside
the ring (``sr_pred`` = 1), a commit after motion (that point was chosen
once motion had ended, so no leg flew to it: a bench row's replay records no
``descent_xy``, a flight row did not end ``ended_by: commit``), the budget
spent before the commit leg began (the replay's walk used every action, as
``trajectory_outcomes`` reads ``budget_before_transit``), or navigation (a
commit leg flew to it and the drone finished outside the ring); then,
by the last place the target was still held: a Judge mis-selection (a
candidate inside the ring was ranked at the last Judge pass), lost in the
sweep (only the pre-flight rankings held one), and a ground miss (no
retained Reasoner's pre-flight candidate lay inside the ring). An episode
whose last pass is not on disk, or whose candidates cannot all be placed
when none lies inside, is counted apart. A bench miss inside the ring whose
replay record is missing is refused.
"""

from __future__ import annotations

import pytest

from benchmarks.citynav.analysis import failure_stages
from tests.citynav.synthetic_run import episode, finalized, finish_run, judge_pass, manifest, write_json

NEAR, FAR = (0.0, 95.0), (0.0, 300.0)


def _trajectory(workdir, descent_xy, *, walk_steps: int = 40, n_steps: int | None = None) -> None:
    n_steps = max(60, walk_steps) if n_steps is None else n_steps
    write_json(workdir / "run" / "compliant_trajectory.json", {
        "descent_xy": descent_xy, "max_steps": 200, "n_steps": n_steps, "walk_steps": walk_steps,
        "leg_end_poses": [], "commit_reached": descent_xy is not None and n_steps < 200})


def test_each_episode_lands_in_one_stage(tmp_path, capsys):
    episode(tmp_path, "win", sr=1)
    episode(tmp_path, "crash", sr=0, status="crashed", commit_path="crash", commit_fid=None)
    episode(tmp_path, "abort", sr=0, commit_path="none", commit_fid=None, steps=0)
    _trajectory(episode(tmp_path, "nav", sr=0, sr_pred=1), [0.0, 95.0])
    _trajectory(episode(tmp_path, "late", sr=0, sr_pred=1), None)
    _trajectory(episode(tmp_path, "walked_out", sr=0, sr_pred=1), [0.0, 95.0], walk_steps=200)
    # The walk ended inside the budget; the commit leg spent the rest of it.
    _trajectory(episode(tmp_path, "leg_out", sr=0, sr_pred=1), [0.0, 95.0], walk_steps=150, n_steps=200)
    episode(tmp_path, "flown_leg", sr=0, sr_pred=1, metrics={"ended_by": "commit"})
    episode(tmp_path, "forced_at_end", sr=0, sr_pred=1, metrics={"ended_by": "unimaged"})

    w = episode(tmp_path, "mis", sr=0, sr_pred=0)
    finalized(w, 0, ["far_0"])
    judge_pass(w, 0, {0: ["far_0", "near_0"]}, {"far_0": FAR, "near_0": NEAR})

    w = episode(tmp_path, "lost", sr=0, sr_pred=0)
    finalized(w, 0, ["near_0"])
    finalized(w, 1, ["near_0"], dropped=True)
    judge_pass(w, 0, {0: ["near_0"]}, {"near_0": NEAR})
    judge_pass(w, 1, {0: ["far_0"]}, {"far_0": FAR})

    w = episode(tmp_path, "miss", sr=0, sr_pred=0)
    finalized(w, 0, ["far_0"])
    # A culled Reasoner's ranking held the target; it never reached the Judge.
    finalized(w, 1, ["near_0"], dropped=True)
    judge_pass(w, 0, {0: ["far_0"]}, {"far_0": FAR, "near_0": NEAR})

    w = episode(tmp_path, "unplaced", sr=0, sr_pred=0)
    finalized(w, 0, ["detected_7"])
    judge_pass(w, 0, {0: ["detected_7"]}, {"detected_7": None})

    w = episode(tmp_path, "unjudged", sr=0, sr_pred=0)
    finalized(w, 0, ["near_0"])

    # Flown, then nothing committed: its Judge pass held the target, but no choice was made.
    w = episode(tmp_path, "uncommitted", sr=0, sr_pred=0, commit_path="judge_lost_to_transport:none",
                commit_fid=None)
    finalized(w, 0, ["near_0"])
    judge_pass(w, 0, {0: ["near_0"]}, {"near_0": NEAR})
    finish_run(tmp_path)

    (r,) = failure_stages.read_roots([tmp_path], tiles=tmp_path / "no_bake")
    assert r["stages"] == {
        "success": 1, "crashed": 1, "preflight_abort": 1, "navigation": 3, "commit_after_motion": 2,
        "budget_before_transit": 1, "judge_mis_selection": 1, "lost_in_sweep": 1, "ground_miss": 1,
        "unresolved": 1, "no_judge_record": 1, "no_commit": 1,
    }
    assert (r["by_episode"]["miss"], r["by_episode"]["walked_out"]) == ("ground_miss", "budget_before_transit")
    assert r["by_episode"]["leg_out"] == "navigation"
    assert r["by_episode"]["uncommitted"] == "no_commit"

    assert failure_stages.main([str(tmp_path), "--tiles", str(tmp_path / "no_bake")]) == 0
    out = capsys.readouterr().out
    assert "ground miss" in out and "budget before transit" in out and "1/15 (6.7%)" in out and "no commit" in out


def test_a_bench_miss_inside_the_ring_with_no_replay_record_is_refused(tmp_path):
    episode(tmp_path, "gone", sr=0, sr_pred=1)
    finish_run(tmp_path)
    with pytest.raises(SystemExit, match="gone committed inside the ring but left no run/compliant_trajectory.json"):
        failure_stages.read_roots([tmp_path], tiles=tmp_path / "no_bake")


def test_a_baseline_root_is_refused(tmp_path):
    episode(tmp_path, "e", sr=0)
    finish_run(tmp_path, manifest(method={"policy": "visa"}))
    with pytest.raises(SystemExit, match="policy visa"):
        failure_stages.read_roots([tmp_path], tiles=tmp_path)
