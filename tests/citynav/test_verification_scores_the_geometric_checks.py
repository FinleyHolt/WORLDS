"""``verification`` reads the sweep's geometric checks per arm, and their agreement with the Examiner.

A record's ``match_score`` above 0.5 passes, below fails, 0.5 is neither;
the Examiner's tier on a leaf is read off the verdict's predicate texts; a
(candidate, question) pair compares the last of each in the episode. The
No-Examiner arm has only the geometry. A stop record from a runner that kept
no checks is refused. Vacuity floor: every geometric tier occurs and one
pair agrees, one disagrees, one is undecided.
"""

from __future__ import annotations

import json

import pytest

from benchmarks.citynav.analysis import verification
from tests.citynav.synthetic_run import episode, finish_run, write_json


def _rec(fid, qid, score, axis="spatial_relation"):
    return {"candidate_fid": fid, "question_id": qid, "referent_fid": "roads_0",
            "attribute_axis": axis, "match_score": score}


def _verdict(fid, leaves, passed=(), failed=()):
    return {"candidate_fid": fid, "resolved_leaves": [{"id": q, "text": t} for q, t in leaves],
            "predicates_passed": list(passed), "predicates_failed": list(failed),
            "predicates_unknown": [], "confidence": 0.8}


def _stop(workdir, k, records, verdicts=()):
    obs = [{"observation": {"target_fid": v.get("candidate_fid", "buildings_1")}, "verdict": v} for v in verdicts]
    write_json(workdir / "compile" / "turn_0000" / f"stop_{k:03d}" / "stop_round.json",
               {"stop_id": f"stop_{k:03d}", "observations_with_verdicts": obs, "sweep_records": records})


Q1, Q2, Q3 = ("r0::q1", "Is it north of the road?"), ("r0::q2", "Is a car beside it?"), ("r0::q3", "Is it red?")


def test_the_tiers_and_the_agreement(tmp_path, capsys):
    full = tmp_path / "full"
    w = episode(full, "a", sr=1)
    # The first stop's fail on q1 is superseded by the second stop's pass.
    _stop(w, 0, [_rec("buildings_1", "r0::q1", 0.2), _rec("buildings_1", "r0::q2", 1.0, "class")])
    _stop(w, 1, [_rec("buildings_1", "r0::q1", 0.9), _rec("buildings_1", "r0::q3", 0.5)],
          [_verdict("buildings_1", [Q1, Q2, Q3], passed=[Q1[1]], failed=[Q2[1]])])
    episode(full, "abort", sr=0, steps=0)
    finish_run(full)

    assert verification.main([str(full), "--json"]) == 0
    (r,) = json.loads(capsys.readouterr().out)
    assert (r["episodes_with_stops"], r["stops"]) == (1, 2)
    assert r["geometric"] == {"pass": 2, "fail": 1, "0.5": 1}
    assert r["by_axis"] == {"class": {"pass": 1, "fail": 0, "0.5": 0},
                            "spatial_relation": {"pass": 1, "fail": 1, "0.5": 1}}
    assert r["paired"] == 3
    assert r["contingency"]["pass"] == {"PASS": 1, "FAIL": 1, "UNKNOWN": 0}
    assert r["contingency"]["0.5"] == {"PASS": 0, "FAIL": 0, "UNKNOWN": 1}
    assert r["agreement"] == {"n": 2, "agree": 1}
    assert verification.main([str(full)]) == 0
    out = capsys.readouterr().out
    assert "  all: pass 2/4 (50.0%)  fail 1/4 (25.0%)  0.5 1/4 (25.0%)" in out
    assert "agreement where both decide: 1/2 (50.0%)" in out


def test_the_no_examiner_arm_has_only_the_geometry(tmp_path, capsys):
    arm = tmp_path / "no_examiner"
    w = episode(arm, "a", sr=0)
    _stop(w, 0, [_rec("buildings_1", "r0::q1", 0.0)], [{}])
    finish_run(arm)
    assert verification.main([str(arm), "--json"]) == 0
    (r,) = json.loads(capsys.readouterr().out)
    assert r["geometric"] == {"pass": 0, "fail": 1, "0.5": 0}
    assert (r["paired"], r["agreement"]) == (0, {"n": 0, "agree": 0})


def test_a_stop_without_its_checks_is_refused(tmp_path):
    w = episode(tmp_path, "a", sr=0)
    write_json(w / "compile" / "turn_0000" / "stop_000" / "stop_round.json", {"stop_id": "stop_000"})
    finish_run(tmp_path)
    with pytest.raises(SystemExit, match="without sweep_records"):
        verification.main([str(tmp_path)])
