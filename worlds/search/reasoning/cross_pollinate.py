"""Cross-pollination sweep for leaf Question nodes.

After each per-stop MLLM examiner call, the sweep walks every active
leaf-Question across every alive reasoner and tries to produce
additional evidence from the runtime ObjectGraph and the current
frame's SAM detections, then folds those records into the per-stop
reasoner-agent decision packet for cross-stop reuse.

The sweep is LLM-free. Two matching rules:

  - ``attribute_axis == "spatial_relation"``: geometric eval against
    the referent's world_xy. Parses a relation token from the leaf's
    ``text`` (``south of``, ``north of``, ``east of``, ``west of``,
    ``near``, ``adjacent to``, ``next to``, ``across from``, ``on the
    corner of``, ``between``) and scores the candidate's world
    position against the referent's world position.

  - All other axes (``class``, ``colour``, ``material``,
    ``street_membership``, ``height``, ``shape``, ``other``):
    SAM-class set-membership match against the leaf's
    ``expected_sam_classes``. The bridge is the runtime ObjectGraph's
    ``prebake_link`` map — for the referent_fid, gather the SAM class
    labels currently linked to it (from the most recent frame's
    mark_table) and intersect with the leaf's expected classes. A
    non-empty intersection scores match=1.0; an empty intersection
    but with linked SAM detections scores match=0.0; when no SAM
    detection links to the referent in this frame the sweep abstains.

This design follows the parse-first principle: the Stage-2 reasoner
chooses the SAM concept union AND the leaves, so the
expected_sam_classes is an exact-match key into SAM's own output
namespace.

Records flow into
:attr:`worlds.search.search_loop._State.cross_pollinate_records` with
``source="sweep"`` so the aggregator and reasoner can distinguish them
from compound MLLM verdicts. Each record carries the leaf's
``question_id`` and ``parent_id`` for tree-rooted audit trails.
"""

from __future__ import annotations

import math
import re
from typing import Any

# ---------------------------------------------------------------------------
# Tunable thresholds
# ---------------------------------------------------------------------------

SPATIAL_BEARING_TOL_DEG = 45.0
SPATIAL_DIST_FLOOR_M = 5.0
SPATIAL_DIST_CEIL_M = 120.0
CLASS_VISIBILITY_DEFAULT = 0.7

_SPATIAL_RE = re.compile(
    r"\b(south of|north of|east of|west of|between|near|on the corner of|"
    r"north-of|south-of|east-of|west-of|adjacent to|next to|across from)\b",
    flags=re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Public surface
# ---------------------------------------------------------------------------


def cross_pollinate_evidence(
    *,
    stop_id: str,
    frame_idx: int,
    active_leaf_questions: list[dict],
    candidate_fids: list[str],
    runtime_graph: Any,
    candidate_world_xy: dict[str, tuple[float, float]] | None = None,
    prebake_link_classes: dict[str, set[str]] | None = None,
) -> list[dict]:
    """Walk every (candidate, leaf-question) pair and emit sweep records.

    ``active_leaf_questions`` is the union of every alive reasoner's
    authored leaf nodes. Each leaf dict carries ``id`` (the
    reasoner-prefixed question id), ``text``, ``referent_fid``,
    ``parent_id``, ``attribute_axis``, and ``expected_sam_classes``.

    ``prebake_link_classes`` maps each prebake fid the runtime
    ObjectGraph has world-bbox-matched a SAM detection to in the
    current frame to the set of SAM class labels covering it. An
    empty / absent map disables the SAM-class branch and leaves all
    non-spatial leaves to abstain.

    Records with ``visibility < 0.1`` are dropped so the archive
    stays bounded.
    """
    if not active_leaf_questions or not candidate_fids or runtime_graph is None:
        return []
    nodes = _iter_nodes(runtime_graph)
    if not nodes:
        return []
    node_by_fid = {fid: node for fid, node in nodes}
    classes_by_prebake = {
        str(fid): {str(c) for c in (cls or set())}
        for fid, cls in (prebake_link_classes or {}).items()
    }

    out: list[dict] = []
    for cand_fid in candidate_fids:
        cand_xy = (
            (candidate_world_xy or {}).get(cand_fid)
            if candidate_world_xy is not None
            else _node_world_xy(node_by_fid.get(cand_fid))
        )
        for leaf in active_leaf_questions:
            if not isinstance(leaf, dict):
                continue
            qid = (leaf.get("id") or "").strip()
            q_text = (leaf.get("text") or leaf.get("question_text") or "").strip()
            ref_fid = (leaf.get("referent_fid") or "").strip()
            axis = (leaf.get("attribute_axis") or "other").strip()
            parent = leaf.get("parent_id")
            if not qid or not q_text or not ref_fid:
                continue
            expected_classes = {
                str(c).strip()
                for c in (leaf.get("expected_sam_classes") or [])
                if isinstance(c, str) and c.strip()
            }
            record = _evaluate_pair(
                stop_id=stop_id,
                frame_idx=frame_idx,
                candidate_fid=cand_fid,
                candidate_xy=cand_xy,
                question_id=qid,
                question_text=q_text,
                referent_fid=ref_fid,
                attribute_axis=axis,
                parent_id=(str(parent) if isinstance(parent, str) else None),
                expected_sam_classes=expected_classes,
                node_by_fid=node_by_fid,
                classes_by_prebake=classes_by_prebake,
            )
            if record is None:
                continue
            if float(record.get("visibility", 0.0)) < 0.1:
                continue
            out.append(record)
    return out


def build_prebake_link_classes_from_mark_table(
    mark_table: list[dict],
) -> dict[str, set[str]]:
    """Aggregate ``{prebake_fid: {sam_class_label, ...}}`` from a mark_table.

    Caller: the engine snapshots the most recent MLLM examiner call's
    mark_table (which already carries ``prebake_link`` on every linked
    row) and hands it to :func:`cross_pollinate_evidence`. Each row's
    ``label`` is added to the set keyed by its ``prebake_link``.
    """
    out: dict[str, set[str]] = {}
    for row in mark_table or []:
        if not isinstance(row, dict):
            continue
        prebake = row.get("prebake_link")
        if not isinstance(prebake, str) or not prebake:
            continue
        label = (row.get("label") or "").strip()
        if not label:
            continue
        out.setdefault(prebake, set()).add(label)
    return out


# ---------------------------------------------------------------------------
# Matching rules
# ---------------------------------------------------------------------------


def _evaluate_pair(
    *,
    stop_id: str,
    frame_idx: int,
    candidate_fid: str,
    candidate_xy: tuple[float, float] | None,
    question_id: str,
    question_text: str,
    referent_fid: str,
    attribute_axis: str,
    parent_id: str | None,
    expected_sam_classes: set[str],
    node_by_fid: dict[str, Any],
    classes_by_prebake: dict[str, set[str]],
) -> dict | None:
    if attribute_axis == "spatial_relation":
        if candidate_xy is None:
            return None
        ref_node = node_by_fid.get(referent_fid)
        if ref_node is None:
            return None
        spatial_record = _evaluate_spatial(
            stop_id=stop_id,
            frame_idx=frame_idx,
            candidate_fid=candidate_fid,
            candidate_xy=candidate_xy,
            question_id=question_id,
            question_text=question_text,
            referent_fid=referent_fid,
            parent_id=parent_id,
            ref_node=ref_node,
        )
        # For spatial relations the reasoner may ALSO supply
        # expected_sam_classes (e.g., "south of the red cars on
        # Willmore Road" expects to find a class in
        # {"red car", "black car", "white car"} near the referent).
        # Combine the geometric score with a class-existence check
        # when the reasoner opted in.
        if spatial_record is None or not expected_sam_classes:
            return spatial_record
        linked_classes = classes_by_prebake.get(referent_fid, set())
        intersect = expected_sam_classes & linked_classes
        if not intersect:
            # Referent not currently covered by any of the expected
            # classes; halve the geometric match because the named
            # class type is absent from the frame at the referent's
            # location.
            spatial_record["match_score"] = float(spatial_record["match_score"]) * 0.5
            spatial_record["evidence_summary"] = (
                spatial_record["evidence_summary"]
                + f"; expected_classes={sorted(expected_sam_classes)} "
                f"not present near referent (linked={sorted(linked_classes)})"
            )[:200]
        else:
            spatial_record["evidence_summary"] = (
                spatial_record["evidence_summary"]
                + f"; expected_classes hit: {sorted(intersect)}"
            )[:200]
        return spatial_record

    # All non-spatial axes: SAM class set-membership against the
    # referent's currently linked classes.
    if not expected_sam_classes:
        # No SAM signal available; let the MLLM grade visually.
        return None
    linked_classes = classes_by_prebake.get(referent_fid, set())
    if not linked_classes:
        # Referent currently has no SAM detection linked; the sweep
        # abstains. The cross-stop archive may still carry evidence
        # from a previous frame when the referent was visible.
        return None
    intersect = expected_sam_classes & linked_classes
    if intersect:
        match_score = 1.0
        ev = (
            f"sam_class_hit axis={attribute_axis} expected={sorted(expected_sam_classes)} "
            f"linked={sorted(linked_classes)}"
        )
    else:
        match_score = 0.0
        ev = (
            f"sam_class_miss axis={attribute_axis} expected={sorted(expected_sam_classes)} "
            f"linked={sorted(linked_classes)}"
        )
    return _make_record(
        stop_id=stop_id,
        frame_idx=frame_idx,
        candidate_fid=candidate_fid,
        question_id=question_id,
        question_text=question_text,
        referent_fid=referent_fid,
        attribute_axis=attribute_axis,
        parent_id=parent_id,
        match_score=match_score,
        visibility=CLASS_VISIBILITY_DEFAULT,
        evidence_summary=ev[:200],
    )


def _evaluate_spatial(
    *,
    stop_id: str,
    frame_idx: int,
    candidate_fid: str,
    candidate_xy: tuple[float, float],
    question_id: str,
    question_text: str,
    referent_fid: str,
    parent_id: str | None,
    ref_node: Any,
) -> dict | None:
    ref_xy = _node_world_xy(ref_node)
    if ref_xy is None:
        return None
    dx = ref_xy[0] - candidate_xy[0]
    dy = ref_xy[1] - candidate_xy[1]
    distance = math.hypot(dx, dy)
    if distance < SPATIAL_DIST_FLOOR_M or distance > SPATIAL_DIST_CEIL_M:
        return None
    bearing = (math.degrees(math.atan2(dx, dy)) + 360.0) % 360.0
    match_text = _SPATIAL_RE.search(question_text)
    if match_text is None:
        return _make_record(
            stop_id=stop_id,
            frame_idx=frame_idx,
            candidate_fid=candidate_fid,
            question_id=question_id,
            question_text=question_text,
            referent_fid=referent_fid,
            attribute_axis="spatial_relation",
            parent_id=parent_id,
            match_score=0.5,
            visibility=min(1.0, max(0.1, 1.0 - distance / SPATIAL_DIST_CEIL_M)),
            evidence_summary=(
                f"unparsed relation; referent bearing={bearing:.0f}deg "
                f"dist={distance:.0f}m"
            )[:200],
        )
    relation = match_text.group(1).lower().replace("-", " ")
    expected_bearing = _expected_bearing_for_relation(relation)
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
        stop_id=stop_id,
        frame_idx=frame_idx,
        candidate_fid=candidate_fid,
        question_id=question_id,
        question_text=question_text,
        referent_fid=referent_fid,
        attribute_axis="spatial_relation",
        parent_id=parent_id,
        match_score=match_score,
        visibility=visibility,
        evidence_summary=ev[:200],
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_record(
    *,
    stop_id: str,
    frame_idx: int,
    candidate_fid: str,
    question_id: str,
    question_text: str,
    referent_fid: str,
    attribute_axis: str,
    parent_id: str | None,
    match_score: float,
    visibility: float,
    evidence_summary: str,
) -> dict:
    return {
        "stop_id": stop_id,
        "frame_idx": int(frame_idx),
        "candidate_fid": candidate_fid,
        "question_id": question_id,
        "question_text": question_text,
        "referent_fid": referent_fid,
        "parent_id": parent_id,
        "attribute_axis": attribute_axis,
        "match_score": max(0.0, min(1.0, float(match_score))),
        "visibility": max(0.0, min(1.0, float(visibility))),
        "evidence_summary": evidence_summary,
        "evidence_mask_fids": [referent_fid],
        "source": "sweep",
    }


def _iter_nodes(runtime_graph: Any) -> list[tuple[str, Any]]:
    nodes_attr = getattr(runtime_graph, "nodes", None)
    if isinstance(nodes_attr, dict):
        return [(str(k), v) for k, v in nodes_attr.items()]
    if hasattr(runtime_graph, "iter_nodes"):
        try:
            return [(str(n.fid), n) for n in runtime_graph.iter_nodes()]
        except Exception:  # noqa: BLE001
            return []
    return []


def _node_world_xy(node: Any) -> tuple[float, float] | None:
    if node is None:
        return None
    for attr in ("world_xy", "centroid_world_xy"):
        xy = getattr(node, attr, None)
        if isinstance(xy, (list, tuple)) and len(xy) >= 2:
            try:
                return float(xy[0]), float(xy[1])
            except (TypeError, ValueError):
                continue
    bbox = getattr(node, "world_bbox", None)
    if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
        try:
            x_lo, y_lo, x_hi, y_hi = (float(v) for v in bbox[:4])
            return (x_lo + x_hi) * 0.5, (y_lo + y_hi) * 0.5
        except (TypeError, ValueError):
            return None
    return None


def _expected_bearing_for_relation(relation: str) -> float | None:
    """Map an operator relation phrase to the expected bearing of the
    referent relative to the candidate.

    The relation describes where the candidate sits relative to the
    referent. The function returns the expected bearing of the
    referent from the candidate (the opposite cardinal).
    """
    r = relation.replace("-", " ").strip()
    if r == "south of":
        return 0.0  # candidate south of referent => referent due north
    if r == "north of":
        return 180.0
    if r == "east of":
        return 270.0
    if r == "west of":
        return 90.0
    if r in {
        "near",
        "adjacent to",
        "next to",
        "between",
        "across from",
        "on the corner of",
    }:
        return None
    return None


def _bearing_delta(a: float, b: float) -> float:
    return abs((a - b + 540.0) % 360.0 - 180.0)


__all__ = [
    "cross_pollinate_evidence",
    "build_prebake_link_classes_from_mark_table",
    "SPATIAL_BEARING_TOL_DEG",
    "SPATIAL_DIST_FLOOR_M",
    "SPATIAL_DIST_CEIL_M",
    "CLASS_VISIBILITY_DEFAULT",
]
