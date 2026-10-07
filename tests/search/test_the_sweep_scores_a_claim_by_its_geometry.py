"""The graph's checks score each claim by its geometry, and say how.

``cross_pollinate_evidence`` turns each (candidate, leaf question) pair into
one record the stop packet prints under the leaf (``match=… vis=… :: …``).
A spatial claim ("west of the depot") is scored by how far the referent's
bearing from the candidate is from the one the relation expects: within 45°
a match, falling from 1.0 to 0.6 at the edge; past it a miss, falling from
0.4 to nothing at 81° off. Its visibility falls with distance, from 1.0 at
the candidate to a floor of 0.2 at 96 m and beyond; a referent nearer than
5 m or farther than 120 m is not checked. A relation the compass cannot
check ("near") scores an undecided 0.5, and so does a question naming no
relation. A spatial claim that also expects a class covering the referent
is halved when none does. A class claim is checked against the labels
segmented over the referent at this stop: a hit is 1.0, a miss 0.0, and
nothing segmented there (or no class expected) is no record at all.
"""

from __future__ import annotations

import math

import pytest

from worlds.search.reasoning.cross_pollinate import cross_pollinate_evidence

CAND = (0.0, 0.0)


def _record(text: str, ref_xy, *, axis: str = "spatial_relation", classes=(), covering=None, **leaf):
    xy = {"cand": CAND, "ref": ref_xy}
    records = cross_pollinate_evidence(
        candidate_fids=["cand"], asked_by={"r0::q1": {"cand"}},
        world_xy_of=xy.get,
        classes_covering=covering or {},
        active_leaf_questions=[{"id": "r0::q1", "text": text, "referent_fid": "ref",
                                "attribute_axis": axis, "expected_sam_classes": list(classes),
                                **leaf}],
    )
    return records[0] if records else None


def _at(bearing_deg: float, distance_m: float) -> tuple[float, float]:
    """A point ``distance_m`` from the candidate at a compass bearing."""
    b = math.radians(bearing_deg)
    return (distance_m * math.sin(b), distance_m * math.cos(b))


@pytest.mark.parametrize("off_by, outcome, score", [
    (0.0, "match", 1.0), (22.5, "match", 0.8), (45.0, "match", 0.6),
    (60.0, "miss", 0.4 - 15.0 / 90.0), (90.0, "miss", 0.0),
])
def test_a_spatial_claim_scores_by_how_far_off_its_bearing_is(off_by, outcome, score):
    # West of the depot: the depot stands due east (90°) of the candidate.
    rec = _record("Is it west of the depot?", _at(90.0 + off_by, 60.0))
    assert f"outcome={outcome}" in rec["evidence_summary"]
    assert f"expected_bearing=90deg actual={(90.0 + off_by) % 360:.0f}deg" in rec["evidence_summary"]
    assert rec["match_score"] == pytest.approx(score)
    assert rec["visibility"] == pytest.approx(0.5)  # 60 m of the 120 m ceiling
    assert rec["attribute_axis"] == "spatial_relation"


def test_every_compass_relation_expects_the_opposite_bearing():
    for text, at in (("south of", 0.0), ("north of", 180.0), ("east of", 270.0), ("west of", 90.0),
                     ("north-of", 180.0)):
        assert _record(f"Is it {text} the depot?", _at(at, 30.0))["match_score"] == 1.0, text


@pytest.mark.parametrize("distance_m, visibility", [(6.0, 0.95), (96.0, 0.2), (110.0, 0.2)])
def test_visibility_falls_with_distance_to_a_floor(distance_m, visibility):
    assert _record("Is it west of the depot?", _at(90.0, distance_m))["visibility"] == pytest.approx(visibility)


@pytest.mark.parametrize("distance_m", [4.9, 120.1])
def test_a_referent_too_near_or_too_far_is_not_checked(distance_m):
    assert _record("Is it west of the depot?", _at(90.0, distance_m)) is None


def test_a_relation_the_compass_cannot_check_is_undecided():
    near = _record("Is it near the depot?", _at(10.0, 30.0))
    assert near["match_score"] == 0.5 and "relation='near' unmapped" in near["evidence_summary"]
    unparsed = _record("Is the depot red?", _at(10.0, 108.0))
    assert unparsed["match_score"] == 0.5 and unparsed["evidence_summary"].startswith("unparsed relation")
    assert unparsed["visibility"] == pytest.approx(0.1)


def test_a_spatial_claim_expecting_a_class_is_halved_when_none_covers_the_referent():
    hit = _record("Is it west of the cars?", _at(90.0, 30.0), classes=["car"], covering={"ref": {"car"}})
    assert hit["match_score"] == 1.0 and "expected_classes hit: ['car']" in hit["evidence_summary"]
    miss = _record("Is it west of the cars?", _at(90.0, 30.0), classes=["car"], covering={"ref": {"van"}})
    assert miss["match_score"] == 0.5
    assert "expected_classes=['car'] not present near referent (covering=['van'])" in miss["evidence_summary"]


def test_a_class_claim_reads_what_is_segmented_over_the_referent():
    hit = _record("Is a car parked there?", _at(0.0, 30.0), axis="class", classes=["car"],
                  covering={"ref": {"car", "van"}})
    assert (hit["match_score"], hit["visibility"]) == (1.0, 0.7)
    assert hit["evidence_summary"] == "sam_class_hit axis=class expected=['car'] covering=['car', 'van']"
    miss = _record("Is a car parked there?", _at(0.0, 30.0), axis="class", classes=["car"],
                   covering={"ref": {"van"}})
    assert miss["match_score"] == 0.0 and miss["evidence_summary"].startswith("sam_class_miss")
    assert _record("Is a car parked there?", _at(0.0, 30.0), axis="class", classes=["car"]) is None
    assert _record("Is it red?", _at(0.0, 30.0), axis="colour", covering={"ref": {"car"}}) is None


def test_a_leaf_missing_its_question_or_referent_is_skipped():
    assert _record("", _at(90.0, 30.0)) is None
    assert _record("Is it west of the depot?", _at(90.0, 30.0), referent_fid="") is None
    assert _record("Is it west of the depot?", None) is None  # the referent does not ground


@pytest.mark.parametrize("text", ["Is it north-east of the road?", "Is it South-West of the road?",
                                  "Is it northeast of the road?"])
def test_an_intercardinal_relation_is_unchecked_however_it_is_spelled(text):
    # The road stands 40 m south-west of the candidate.
    rec = _record(text, _at(225.0, 40.0))
    assert rec["match_score"] == pytest.approx(0.5)
    assert "east of" not in rec["evidence_summary"] and "west of" not in rec["evidence_summary"]
