"""``examiner_calibration`` grades the Examiner's verdicts on ranked candidates against the ring.

A prior candidate is placed from the bake, a detected one from the
attempt's ``run/graph.json``; one neither places is counted unplaced, and
a verdict on a fid no Reasoner ranked is left out. Vacuity floor: each
verdict tier and three confidence bins hold one verdict, inside and outside
the ring both occur.
"""

from __future__ import annotations

import json

from benchmarks.citynav.analysis import examiner_calibration
from tests.citynav.synthetic_run import episode, finish_run, write_json


def _bake(tiles):
    # Cell centres: x = (col + 0.5) * 2, y = (row + 0.5) * 2.
    write_json(tiles / "birmingham_block_0_features.json", {"buildings": [
        {"centroid_row": 49.5, "centroid_col": -0.5},   # (0, 100): the target
        {"centroid_row": 9.5, "centroid_col": -0.5},    # (0, 20): 80 m away
        {"centroid_row": 49.5, "centroid_col": -0.5},
    ]})
    write_json(tiles / "birmingham_block_0_meta.json",
               {"bounds": {"x_min": 0.0, "y_min": 0.0}, "cell_size_m": 2.0})
    return tiles


def _verdict(fid, confidence, passed=(), failed=()):
    return {"candidate_fid": fid, "predicates_passed": list(passed),
            "predicates_failed": list(failed), "confidence": confidence}


def test_verdicts_and_confidence_against_the_ring(tmp_path, capsys):
    tiles = _bake(tmp_path / "bake")
    root = tmp_path / "full"
    w = episode(root, "a", sr=1, target_xy=(0.0, 100.0))
    verdicts = [
        _verdict("buildings_0", 0.9, passed=["q"]),
        _verdict("buildings_1", 0.3, passed=["p"], failed=["q"]),
        _verdict("detected_0", 0.5),
        _verdict("detected_9", 1.0, passed=["q"]),   # not in the graph: unplaced
        _verdict("buildings_2", 0.9, passed=["q"]),  # never ranked: left out
    ]
    write_json(w / "compile" / "turn_0000" / "stop_000" / "stop_round.json", {
        "observations_with_verdicts": [{"observation": {}, "verdict": v} for v in [*verdicts, {}]],
        "sweep_records": [],
        "replies": {"0": {"kind": "record_evidence", "candidates": [
            {"target_fid": f} for f in ("buildings_0", "buildings_1", "detected_0", "detected_9")]}},
    })
    write_json(w / "run" / "graph.json", {"detected_0": [0.0, 90.0, "car"]})
    episode(root, "abort", sr=0, steps=0)
    finish_run(root)

    assert examiner_calibration.main([str(root), "--tiles", str(tiles), "--json"]) == 0
    (r,) = json.loads(capsys.readouterr().out)
    assert (r["ring_m"], r["verdicts"], r["unplaced"]) == (20.0, 3, 1)
    assert r["by_verdict"] == {"PASS": {"n": 1, "inside": 1}, "FAIL": {"n": 1, "inside": 0},
                               "UNKNOWN": {"n": 1, "inside": 1}}
    assert [(b["n"], b["inside"]) for b in r["by_confidence"]] == [(0, 0), (1, 0), (1, 1), (0, 0), (1, 1)]
    assert r["by_confidence"][4]["mean_confidence"] == 0.9
    assert examiner_calibration.main([str(root), "--tiles", str(tiles)]) == 0
    assert "  FAIL     0/1 (0.0%)" in capsys.readouterr().out


def test_the_no_examiner_arm_grades_nothing(tmp_path, capsys):
    root = tmp_path / "no_examiner"
    w = episode(root, "a", sr=0)
    write_json(w / "compile" / "turn_0000" / "stop_000" / "stop_round.json", {
        "observations_with_verdicts": [{"observation": {"target_fid": "buildings_0"}, "verdict": {}}],
        "sweep_records": [], "replies": {"0": {"candidates": [{"target_fid": "buildings_0"}]}},
    })
    finish_run(root)
    assert examiner_calibration.main([str(root), "--tiles", str(tmp_path), "--json"]) == 0
    (r,) = json.loads(capsys.readouterr().out)
    assert (r["verdicts"], r["unplaced"]) == (0, 0)


def test_a_candidate_ranked_only_pre_flight_is_graded(tmp_path, capsys):
    # The stop's replies come after its verdicts: a FAIL'd candidate every
    # Reasoner then carries on past still counts, ranked as it was pre-flight.
    tiles = _bake(tmp_path / "bake")
    root = tmp_path / "full"
    w = episode(root, "a", sr=0, target_xy=(0.0, 100.0))
    write_json(w / "compile" / "turn_0000" / "finalized" / "r0.json", {
        "reasoner_id": 0, "error": None, "receipt": {"target_noun": "building"},
        "tour_plan_observations": [{"target_fid": "buildings_1"}],
        "tour_plan_receipt": {"bindings": [
            {"name": "building", "status": "resolved", "candidates": [{"feature_id": "buildings_1"}]}]},
    })
    write_json(w / "compile" / "turn_0000" / "stop_000" / "stop_round.json", {
        "observations_with_verdicts": [{"observation": {}, "verdict": _verdict("buildings_1", 0.3, failed=["q"])}],
        "sweep_records": [], "replies": {"0": {"kind": "carry_on"}},
    })
    finish_run(root)
    assert examiner_calibration.main([str(root), "--tiles", str(tiles), "--json"]) == 0
    (r,) = json.loads(capsys.readouterr().out)
    assert r["by_verdict"]["FAIL"] == {"n": 1, "inside": 0}
