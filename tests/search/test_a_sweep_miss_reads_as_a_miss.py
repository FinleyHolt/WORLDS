"""A sweep record that missed reaches the Reasoner as a miss, not as neutral.

The graph's checks score a leaf on a candidate from 0.0 (a miss: the
expected class is not segmented on the referent, or the bearing is far off)
to 1.0 (a match). The stop packet prints that score under the leaf; a 0.0
that printed as 0.50 told the Reasoner a refuted claim was undecided. Only a
record that carries no score at all reads as 0.50.
"""

from __future__ import annotations

from worlds.search.reasoning.packets import build_stop_decision_packet


def _packet(score) -> str:
    record = {"question_id": "r0::q1", "visibility": 0.7, "evidence_summary": "outcome=x"}
    if score is not None:
        record["match_score"] = score
    return build_stop_decision_packet(
        stop_id="stop_000", pose_xy=(0.0, 0.0), alt_m=90.0, heading_deg=0.0, step_idx=0,
        observations_with_verdicts=[],
        questions=[{"id": "r0::q1", "kind": "leaf", "text": "is the roof red?",
                    "referent_fid": "buildings_1"}],
        candidate_fids=["buildings_1"],
        sweep_by_fid={"buildings_1": [record]},
    )


def test_a_miss_prints_as_zero():
    assert "match=0.00" in _packet(0.0)


def test_a_match_prints_as_one_and_no_score_as_neutral():
    assert "match=1.00" in _packet(1.0)
    assert "match=0.50" in _packet(None)
