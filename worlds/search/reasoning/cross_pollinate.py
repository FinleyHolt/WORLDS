"""Cross-pollination sweep for leaf Question nodes.

At each stop the sweep walks every active leaf-Question across every
alive reasoner and checks it against the graph and the stop's segmented
objects, then folds those records into the per-stop reasoner-agent
decision packet for cross-stop reuse. It runs in every arm, the
no-Examiner arm included.

The sweep is LLM-free. Two matching rules:

  - ``attribute_axis == "spatial_relation"``: geometric eval of the
    candidate's world position against the referent's. Parses a relation
    token from the leaf's ``text`` (``south of``, ``north of``, ``east
    of``, ``west of``, ``near``, ``adjacent to``, ``next to``, ``across
    from``, ``on the corner of``, ``between``) and scores the bearing on
    the compass Find and Inspect report
    (:func:`worlds.sws.spatial.compass_bearing_deg`).

  - All other axes (``class``, ``colour``, ``material``,
    ``street_membership``, ``height``, ``shape``, ``other``):
    SAM-class set-membership against the leaf's
    ``expected_sam_classes``. The bridge is
    :func:`classes_covering_objects`: the labels of the objects segmented
    at this stop whose footprints cover the referent's. A non-empty
    intersection scores match=1.0; an empty intersection with covering
    detections scores match=0.0; when nothing segmented at this stop
    covers the referent the sweep abstains. The check reads the
    referent alone, so its record is the referent's and that of the
    candidates whose observations ask the leaf, never another
    candidate's.

The Reasoner chooses the SAM concepts (at Interpret) AND the leaves (at
Ask), so the
expected_sam_classes is an exact-match key into SAM's own output
namespace.

Records flow into
:attr:`worlds.search.loop_state._State.cross_pollinate_records`; each
carries the candidate, the leaf's ``question_id`` and the check's score,
visibility and one-line summary, which the stop packet renders under the
leaf.
"""

from __future__ import annotations

import math
import re
from typing import Any, Callable

import numpy as np

from worlds.sws.graph.mask_cache import get_mask_cache
from worlds.sws.spatial import compass_bearing_deg

# ---------------------------------------------------------------------------
# Tunable thresholds
# ---------------------------------------------------------------------------

SPATIAL_BEARING_TOL_DEG = 45.0
SPATIAL_DIST_FLOOR_M = 5.0
SPATIAL_DIST_CEIL_M = 120.0
CLASS_VISIBILITY_DEFAULT = 0.7

_SPATIAL_RE = re.compile(
    r"(?<![\w-])(south of|north of|east of|west of|between|near|on the corner of|"
    r"north-of|south-of|east-of|west-of|adjacent to|next to|across from)\b",
    flags=re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Public surface
# ---------------------------------------------------------------------------


def cross_pollinate_evidence(
    *,
    active_leaf_questions: list[dict],
    candidate_fids: list[str],
    asked_by: dict[str, set[str]],
    world_xy_of: Callable[[str], tuple[float, float] | None],
    classes_covering: dict[str, set[str]],
) -> list[dict]:
    """Walk every (candidate, leaf-question) pair and emit sweep records.

    ``active_leaf_questions`` is the union of every alive reasoner's
    authored leaf nodes. Each leaf dict carries ``id`` (the
    reasoner-prefixed question id), ``text``, ``referent_fid``,
    ``attribute_axis``, and ``expected_sam_classes``.
    ``asked_by`` maps a leaf's id to the candidates whose observations
    ask it; a non-spatial leaf is checked only on its referent and on
    those.

    ``world_xy_of`` places a graph object in the world frame, ``None`` when
    it does not ground. ``classes_covering`` maps an object's fid to the
    labels of the objects segmented at this stop that cover it
    (:func:`classes_covering_objects`).
    """
    out: list[dict] = []
    for cand_fid in candidate_fids:
        cand_xy = world_xy_of(cand_fid)
        for leaf in active_leaf_questions:
            if not isinstance(leaf, dict):
                continue
            qid = (leaf.get("id") or "").strip()
            q_text = (leaf.get("text") or leaf.get("question_text") or "").strip()
            ref_fid = (leaf.get("referent_fid") or "").strip()
            axis = (leaf.get("attribute_axis") or "other").strip()
            if not qid or not q_text or not ref_fid:
                continue
            if (
                axis != "spatial_relation"
                and cand_fid != ref_fid
                and cand_fid not in asked_by.get(qid, ())
            ):
                continue
            expected_classes = {
                str(c).strip()
                for c in (leaf.get("expected_sam_classes") or [])
                if isinstance(c, str) and c.strip()
            }
            covering = classes_covering.get(ref_fid, set())
            intersect = expected_classes & covering
            if axis == "spatial_relation":
                ref_xy = world_xy_of(ref_fid)
                if cand_xy is None or ref_xy is None:
                    continue
                record = _evaluate_spatial(cand_fid, cand_xy, qid, q_text, ref_fid, ref_xy)
                if record is None:
                    continue
                # A spatial leaf may ALSO name expected_sam_classes ("south of
                # the red cars on Willmore Road"): the geometric score is
                # combined with a class-existence check at the referent, and
                # halved when no expected class covers it.
                if expected_classes and not intersect:
                    record["match_score"] = float(record["match_score"]) * 0.5
                    record["evidence_summary"] = (
                        record["evidence_summary"]
                        + f"; expected_classes={sorted(expected_classes)} "
                        f"not present near referent (covering={sorted(covering)})"
                    )[:200]
                elif expected_classes:
                    record["evidence_summary"] = (
                        record["evidence_summary"]
                        + f"; expected_classes hit: {sorted(intersect)}"
                    )[:200]
                out.append(record)
                continue
            # Every other axis: SAM class set-membership against the classes
            # covering the referent. With no expected class there is nothing
            # to check (the Examiner grades it visually); with nothing
            # segmented over the referent at this stop the sweep abstains
            # (the cross-stop archive may still carry an earlier frame's).
            if not expected_classes or not covering:
                continue
            hit = "sam_class_hit" if intersect else "sam_class_miss"
            ev = (
                f"{hit} axis={axis} expected={sorted(expected_classes)} "
                f"covering={sorted(covering)}"
            )
            out.append(_make_record(
                cand_fid, qid, q_text, ref_fid, axis, 1.0 if intersect else 0.0,
                CLASS_VISIBILITY_DEFAULT, ev[:200],
            ))
    return out


def classes_covering_objects(
    graph: Any, labels_by_detection: dict[str, str]
) -> dict[str, set[str]]:
    """``{fid: {label, ...}}``: the labels of this stop's segmented objects
    whose footprints overlap each graph object's, a detection's own label
    included.

    ``labels_by_detection`` maps each detection segmented at the stop to the
    SAM label it was segmented under. Footprints are the graph's mask
    cache, the cells the footprint relations are built from.
    """
    cache = get_mask_cache(graph)
    out: dict[str, set[str]] = {}
    if cache is None:
        return out
    for det_fid, label in labels_by_detection.items():
        if not label:
            continue
        try:
            cells = cache.read_cells(det_fid)
        except KeyError:
            continue
        flat = cells[:, 0].astype(np.int64) * cache.W + cells[:, 1]
        for idx in np.flatnonzero(cache.iou_against_cells(flat) > 0.0):
            out.setdefault(cache.fids[int(idx)], set()).add(label)
    return out


# ---------------------------------------------------------------------------
# Matching rules
# ---------------------------------------------------------------------------


def _evaluate_spatial(
    candidate_fid: str,
    candidate_xy: tuple[float, float],
    question_id: str,
    question_text: str,
    referent_fid: str,
    referent_xy: tuple[float, float],
) -> dict | None:
    dx = referent_xy[0] - candidate_xy[0]
    dy = referent_xy[1] - candidate_xy[1]
    distance = math.hypot(dx, dy)
    if distance < SPATIAL_DIST_FLOOR_M or distance > SPATIAL_DIST_CEIL_M:
        return None
    # World y is north, as a larger row is: the graph's compass.
    bearing = compass_bearing_deg(dy, dx)
    match_text = _SPATIAL_RE.search(question_text)
    if match_text is None:
        return _make_record(
            candidate_fid, question_id, question_text, referent_fid, "spatial_relation", 0.5,
            min(1.0, max(0.1, 1.0 - distance / SPATIAL_DIST_CEIL_M)),
            f"unparsed relation; referent bearing={bearing:.0f}deg dist={distance:.0f}m"[:200],
        )
    relation = match_text.group(1).lower().replace("-", " ")
    expected_bearing = _REFERENT_BEARING.get(relation)
    if expected_bearing is None:
        match_score = 0.5
        ev = (
            f"relation={relation!r} unmapped; bearing={bearing:.0f}deg "
            f"dist={distance:.0f}m"
        )
    else:
        delta = _bearing_delta(bearing, expected_bearing)
        if delta <= SPATIAL_BEARING_TOL_DEG:
            match_score = 1.0 - delta / SPATIAL_BEARING_TOL_DEG * 0.4
            outcome = "match"
        else:
            match_score = max(0.0, 0.4 - (delta - SPATIAL_BEARING_TOL_DEG) / 90.0)
            outcome = "miss"
        ev = (
            f"relation={relation!r} expected_bearing={expected_bearing:.0f}deg "
            f"actual={bearing:.0f}deg delta={delta:.0f}deg dist={distance:.0f}m "
            f"outcome={outcome}"
        )
    visibility = min(1.0, max(0.2, 1.0 - distance / SPATIAL_DIST_CEIL_M))
    return _make_record(
        candidate_fid, question_id, question_text, referent_fid, "spatial_relation",
        match_score, visibility, ev[:200],
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_record(
    candidate_fid: str,
    question_id: str,
    question_text: str,
    referent_fid: str,
    attribute_axis: str,
    match_score: float,
    visibility: float,
    evidence_summary: str,
) -> dict:
    return {
        "candidate_fid": candidate_fid,
        "question_id": question_id,
        "question_text": question_text,
        "referent_fid": referent_fid,
        "attribute_axis": attribute_axis,
        "match_score": max(0.0, min(1.0, float(match_score))),
        "visibility": max(0.0, min(1.0, float(visibility))),
        "evidence_summary": evidence_summary,
    }


#: The bearing of the referent from the candidate for each cardinal relation
#: (the relation says where the candidate sits, so the referent lies the
#: opposite way: a candidate "south of" its referent sees it due north). The
#: other relations (near, adjacent to, next to, between, across from, on the
#: corner of) name no bearing.
_REFERENT_BEARING = {"south of": 0.0, "north of": 180.0, "east of": 270.0, "west of": 90.0}


def _bearing_delta(a: float, b: float) -> float:
    return abs((a - b + 540.0) % 360.0 - 180.0)


__all__ = [
    "cross_pollinate_evidence",
    "classes_covering_objects",
    "SPATIAL_BEARING_TOL_DEG",
    "SPATIAL_DIST_FLOOR_M",
    "SPATIAL_DIST_CEIL_M",
    "CLASS_VISIBILITY_DEFAULT",
]
