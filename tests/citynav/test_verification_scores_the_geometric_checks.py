"""``verification`` reads the sweep's geometric checks per arm, and their agreement with the Examiner.

A record's sweep ``outcome`` passes (a bearing match, a class hit), fails
(a bearing miss, a class miss) or has no bearing;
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


def _rec(fid, qid, outcome, axis="spatial_relation"):
    return {"candidate_fid": fid, "question_id": qid, "attribute_axis": axis, "outcome": outcome}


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
    _stop(w, 0, [_rec("buildings_1", "r0::q1", "miss"), _rec("buildings_1", "r0::q2", "sam_class_hit", "class")])
    _stop(w, 1, [_rec("buildings_1", "r0::q1", "match"), _rec("buildings_1", "r0::q3", "unparsed")],
          [_verdict("buildings_1", [Q1, Q2, Q3], passed=[Q1[1]], failed=[Q2[1]])])
    episode(full, "abort", sr=0, steps=0)
    finish_run(full)

    assert verification.main([str(full), "--json"]) == 0
    (r,) = json.loads(capsys.readouterr().out)
    assert (r["episodes_with_stops"], r["stops"]) == (1, 2)
    assert r["geometric"] == {"pass": 2, "fail": 1, "no bearing": 1}
    assert r["by_axis"] == {"class": {"pass": 1, "fail": 0, "no bearing": 0},
                            "spatial_relation": {"pass": 1, "fail": 1, "no bearing": 1}}
    assert r["paired"] == 3
    assert r["contingency"]["pass"] == {"PASS": 1, "FAIL": 1, "UNKNOWN": 0}
    assert r["contingency"]["no bearing"] == {"PASS": 0, "FAIL": 0, "UNKNOWN": 1}
    assert r["agreement"] == {"n": 2, "agree": 1}
    assert verification.main([str(full)]) == 0
    out = capsys.readouterr().out
    assert "  all: pass 2/4 (50.0%)  fail 1/4 (25.0%)  no bearing 1/4 (25.0%)" in out
    assert "agreement where both decide: 1/2 (50.0%)" in out


def test_the_no_examiner_arm_has_only_the_geometry(tmp_path, capsys):
    arm = tmp_path / "no_examiner"
    w = episode(arm, "a", sr=0)
    _stop(w, 0, [_rec("buildings_1", "r0::q1", "miss")], [{}])
    finish_run(arm)
    assert verification.main([str(arm), "--json"]) == 0
    (r,) = json.loads(capsys.readouterr().out)
    assert r["geometric"] == {"pass": 0, "fail": 1, "no bearing": 0}
    assert (r["paired"], r["agreement"]) == (0, {"n": 0, "agree": 0})


@pytest.mark.parametrize("records", [{}, {"sweep_records": [
    {"candidate_fid": "buildings_1", "question_id": "r0::q1", "attribute_axis": "other"}]}])
def test_a_stop_without_its_checks_is_refused(tmp_path, records):
    w = episode(tmp_path, "a", sr=0)
    write_json(w / "compile" / "turn_0000" / "stop_000" / "stop_round.json", {"stop_id": "stop_000", **records})
    finish_run(tmp_path)
    with pytest.raises(SystemExit, match="without sweep_records or a sweep record without an outcome"):
        verification.main([str(tmp_path)])


def test_a_halved_spatial_score_keeps_the_sweeps_own_outcome(tmp_path, capsys):
    """A spatial leaf whose expected classes cover nothing near the referent
    has its score halved: a bearing match at 0.5 still passes, and a
    relation the sweep could not parse (0.25) has no bearing, not a fail.
    The records are the sweep's own, kept as ``stop_round.json`` keeps them."""
    from worlds.search.reasoning.cross_pollinate import cross_pollinate_evidence
    from worlds.search.stop_round import _SWEEP_RECORD_KEYS

    leaves = [{"id": qid, "text": text, "referent_fid": "roads_0", "attribute_axis": "spatial_relation",
               "expected_sam_classes": ["car"]}
              for qid, text in (("r0::q1", "Is it north of the road?"), ("r0::q2", "Is a car beside it?"))]
    xy = {"buildings_1": (0.0, 50.0), "roads_0": (0.0, 0.0)}
    records = cross_pollinate_evidence(active_leaf_questions=leaves, candidate_fids=["buildings_1"],
                                       asked_by={}, world_xy_of=xy.get, classes_covering={})
    assert sorted(r["match_score"] for r in records) == [0.25, 0.5]
    w = episode(tmp_path, "a", sr=1)
    _stop(w, 0, [{k: r[k] for k in _SWEEP_RECORD_KEYS} for r in records])
    finish_run(tmp_path)
    assert verification.main([str(tmp_path), "--json"]) == 0
    (r,) = json.loads(capsys.readouterr().out)
    assert r["geometric"] == {"pass": 1, "fail": 0, "no bearing": 1}
