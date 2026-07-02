"""Provenance classification over the one enriched world-state graph.

The runtime carries a single ``ObjectGraph`` that starts as the baked prebake
graph and accumulates SAM-detected nodes in flight (enrichment is ephemeral —
never serialized, so every run starts at the prebake seed). A node's
provenance is derived, not stored, from two fields that already exist on
``MapObject``:

  - ``provenance``          — ``"prebaked"`` (map prior) or ``"detected"``
                              (SAM, in flight).
  - ``matched_prebake_id``  — written on every detected-node upsert by the
                              geometry-only mask-overlap matcher in
                              ``world_state.graph.runtime``. The link points
                              from a detection to the prebake footprint it
                              sits inside.

Inverting those links yields three states the agent reasons over:

  PRIOR            a prebake node no detection has matched.
  PRIOR_CONFIRMED  a prebake node >= 1 detection has matched (the drone has
                   now seen the map feature).
  RUNTIME          a detected node with no prebake match (a fresh in-flight
                   object the map did not have).

A detected node that *did* match a prebake node is folded into that prebake
node: the surface yields the prebake row tagged ``PRIOR_CONFIRMED`` (it
carries the precise footprint geometry the matcher rewards detections for
sitting inside), with the detection's perception evidence attached read-only,
and suppresses the detected twin so the same physical object is one row.

The matcher is geometry-only by audited decision (see
``world_state/graph/runtime.py`` ``_find_prebake_overlap_match_batch``: SAM
open-vocab labels and CityRefer categories describe the same physical object
at different granularities, so a class-string gate produced false negatives).
This module classifies on top of the matcher's stored output; it never adds
a second association rule and must not reintroduce class gating.
"""

from __future__ import annotations

from collections.abc import Iterator

from worlds.sws.graph.model import MapObject, ObjectGraph

PRIOR = "prior"
PRIOR_CONFIRMED = "prior_confirmed"
RUNTIME = "runtime"

# How many open-vocab attribute keys to surface per enriched node, ranked by
# total observation count. Mirrors the cap the tool surface applied before
# unification so the agent context stays bounded under a runaway vocabulary.
_TOP_ATTRS_K = 5


def build_confirmed_set(graph: ObjectGraph | None) -> set[str]:
    """Prebake ids that at least one detected node has matched.

    One O(N_detected) pass. Recompute once per ``ToolContext`` build.
    """
    if graph is None:
        return set()
    confirmed: set[str] = set()
    for node in graph.nodes.values():
        if getattr(node, "provenance", "prebaked") != "detected":
            continue
        pid = getattr(node, "matched_prebake_id", None)
        if pid:
            confirmed.add(pid)
    return confirmed


def classify_node(node: MapObject, confirmed_set: set[str]) -> str:
    """Return ``PRIOR`` / ``PRIOR_CONFIRMED`` / ``RUNTIME`` for one node."""
    if getattr(node, "provenance", "prebaked") == "detected":
        return RUNTIME
    return PRIOR_CONFIRMED if node.id in confirmed_set else PRIOR


def _detection_evidence(node: MapObject) -> dict:
    """Read-only perception evidence carried by a detected node.

    Used to annotate the surfaced ``PRIOR_CONFIRMED`` / ``RUNTIME`` row.
    Ranks open-vocab ``semantic_attributes`` by total observation count and
    surfaces the most-observed ``sam_label`` separately for convenience.
    """
    attrs = getattr(node, "semantic_attributes", {}) or {}
    sam_bucket = attrs.get("sam_label") or {}
    sam_label = max(sam_bucket.items(), key=lambda kv: kv[1])[0] if sam_bucket else None
    ranked: list[tuple[str, str, int]] = []
    for key, counts in attrs.items():
        if not counts:
            continue
        top_value = max(counts.items(), key=lambda kv: kv[1])[0]
        ranked.append((key, str(top_value), sum(counts.values())))
    ranked.sort(key=lambda t: (-t[2], t[0]))
    return {
        "sam_label": sam_label,
        "attributes": {k: v for (k, v, _) in ranked[:_TOP_ATTRS_K]},
        "observation_count": int(getattr(node, "observation_count", 0)),
        "confidence": float(getattr(node, "confidence", 0.0)),
        "track_id": getattr(node, "track_id", None),
    }


def iter_unified_nodes(
    graph: ObjectGraph | None,
) -> Iterator[tuple[str, MapObject, str, dict]]:
    """Yield ``(fid, node, provenance_state, evidence)`` over the one graph.

    Detected nodes that matched a prebake node are folded into that prebake
    node (the detected twin is suppressed); the surfaced prebake row is
    tagged ``PRIOR_CONFIRMED`` and carries the aggregated detection evidence
    (``runtime_member_ids`` lists every detection folded in, observation
    counts summed, confidence taken as the max). Unmatched detected nodes are
    yielded standalone as ``RUNTIME``. Prebake nodes with no match are
    ``PRIOR`` with an empty evidence dict.

    Tie policy: a detection's single best prebake match is already resolved
    upstream by the batch matcher (``matched_prebake_id`` stores one id); this
    function consumes that link and adds no second rule. Many detections may
    fold into one prebake node — it is ``PRIOR_CONFIRMED`` regardless of
    cardinality. A ``matched_prebake_id`` that does not resolve to a prebake
    node in this graph is treated defensively as an unmatched ``RUNTIME``.
    """
    if graph is None:
        return

    nodes = graph.nodes
    # Group detected nodes by the prebake id they matched (if any).
    folded: dict[str, list[MapObject]] = {}
    standalone_runtime: list[MapObject] = []
    for node in nodes.values():
        if getattr(node, "provenance", "prebaked") != "detected":
            continue
        pid = getattr(node, "matched_prebake_id", None)
        target = nodes.get(pid) if pid else None
        if (
            pid
            and target is not None
            and getattr(target, "provenance", "prebaked") != "detected"
        ):
            folded.setdefault(pid, []).append(node)
        else:
            standalone_runtime.append(node)

    for fid, node in nodes.items():
        prov = getattr(node, "provenance", "prebaked")
        if prov == "detected":
            continue  # emitted below (folded twins suppressed)
        members = folded.get(fid)
        if members:
            ev = _detection_evidence(
                max(members, key=lambda m: int(getattr(m, "observation_count", 0)))
            )
            ev["runtime_member_ids"] = [m.id for m in members]
            ev["observation_count"] = sum(
                int(getattr(m, "observation_count", 0)) for m in members
            )
            ev["confidence"] = max(
                (float(getattr(m, "confidence", 0.0)) for m in members), default=0.0
            )
            yield fid, node, PRIOR_CONFIRMED, ev
        else:
            yield fid, node, PRIOR, {}

    for node in standalone_runtime:
        yield node.id, node, RUNTIME, _detection_evidence(node)
