"""episode_trace prints one episode's every Fig. 4 number off its attempt directory.

The pre-flight votes (each retained Reasoner's rank 0) and rankings, the
requested map objects and stops of every compile turn, the Examiner's
PASS / FAIL / UNKNOWN counts per graded candidate (an observation the
Examiner graded nothing at, its verdict empty, is no line), each Judge pass,
the commit, and every named candidate's distance to the target.
"""

from __future__ import annotations

import pytest

from benchmarks.citynav.analysis import episode_trace
from tests.citynav.synthetic_run import episode, finalized, finish_run, judge_pass, write_json

NEAR, FAR = (0.0, 97.6), (0.0, 170.8)


def _turn(workdir, n, fids, stops):
    write_json(workdir / "compile" / f"turn_{n:04d}" / "tour.json", {
        "per_reasoner_plans": [{"observations": [{"observation": {"target_fid": f}} for f in fids]}],
        "stops": [{"stop_id": f"stop_{i:03d}"} for i in range(stops)],
    })


def _verdict(fid, passed, failed, unknown, confidence):
    return {"observation": {"target_fid": fid}, "verdict": {
        "candidate_fid": fid, "predicates_passed": passed, "predicates_failed": failed,
        "predicates_unknown": unknown, "confidence": confidence, "satisfying_fid": None}}


@pytest.fixture
def root(tmp_path):
    w = episode(tmp_path, "e", sr=1, commit_fid="near_0")
    finalized(w, 0, ["near_0", "far_0"])
    finalized(w, 1, ["far_0"])
    finalized(w, 2, ["near_0"])
    finalized(w, 3, ["far_0"], dropped=True)
    # One Interpret failed: five launched, four went on to Ground and Ask.
    write_json(w / "compile" / "turn_0000" / "race.json",
               {"interpret": {"n_launch": 5}, "ground_and_ask": {"n_launch": 4}})
    _turn(w, 0, ["near_0", "far_0", "roads_0"], 2)
    _turn(w, 1, ["near_0"], 1)
    write_json(w / "compile" / "turn_0000" / "stop_000" / "stop_round.json", {"observations_with_verdicts": [
        _verdict("near_0", ["q1"], [], ["q2"], 0.8), {"observation": {"target_fid": "roads_0"}, "verdict": {}},
        _verdict("far_0", [], ["q1"], [], 0.7)]})
    judge_pass(w, 0, {0: ["near_0", "far_0"], 1: ["far_0"], 2: ["near_0"]}, {"near_0": NEAR, "far_0": FAR},
               {"terminal": "request_second_pass", "viewpoints_to_revisit": [{"target_fid": "far_0"}]})
    judge_pass(w, 2, {0: ["near_0"], 1: ["far_0"], 2: ["near_0"]}, {"near_0": NEAR, "far_0": FAR},
               {"terminal": "submit_final_target", "target_fid": "near_0", "commit_path": "judge",
                "world_xy_resolved": list(NEAR)}, commit=True)
    return finish_run(tmp_path)


def test_every_number_of_the_trace(root, capsys):
    t = episode_trace.trace(root, "e", root / "no_bake")
    assert t["preflight"] == {
        "launched": 5, "retained": [0, 1, 2], "votes": {"near_0": 2, "far_0": 1},
        "rankings": {"0": ["near_0", "far_0"], "1": ["far_0"], "2": ["near_0"]},
    }
    assert t["tours"] == [{"turn": 0, "objects": 3, "stops": 2}, {"turn": 1, "objects": 1, "stops": 1}]
    assert t["examiner"] == [
        {"turn": 0, "stop": "stop_000", "fid": "near_0", "passed": 1, "failed": 0, "unknown": 1,
         "confidence": 0.8, "satisfying_fid": None},
        {"turn": 0, "stop": "stop_000", "fid": "far_0", "passed": 0, "failed": 1, "unknown": 0,
         "confidence": 0.7, "satisfying_fid": None},
    ]
    first, last = t["judge"]
    # Passes are numbered in order, whatever extension index their file carries.
    assert first == {"pass": 1, "terminal": "request_second_pass", "target_fid": None,
                     "revisit": ["far_0"], "votes": {"near_0": 2, "far_0": 1}, "commit_path": None}
    assert (last["pass"], last["terminal"], last["target_fid"], last["votes"]) == (
        2, "submit_final_target", "near_0", {"near_0": 2, "far_0": 1})
    assert t["commit"] == {"fid": "near_0", "commit_path": "judge", "xy": list(NEAR), "distance_m": 2.4}
    assert t["distances"] == {"far_0": 70.8, "near_0": 2.4}

    assert episode_trace.main([str(root), "e", "--tiles", str(root / "no_bake")]) == 0
    out = capsys.readouterr().out
    assert "pre-flight votes (rank 0 of 3 retained of 5 launched): near_0=2, far_0=1" in out
    assert "near_0 (2.4 m)" in out and "far_0 (70.8 m)" in out
    assert "Judge pass 2: submit_final_target near_0 (2.4 m)" in out
    assert "Examiner at turn 0 stop_000: near_0 PASS 1 FAIL 0 UNKNOWN 1 (confidence 0.80)" in out


def test_an_episode_the_root_never_ran_is_refused(root):
    with pytest.raises(SystemExit, match="no attempt of nowhere"):
        episode_trace.trace(root, "nowhere", root)
