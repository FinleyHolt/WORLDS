"""Provenance classification over the one enriched world-state graph.

The runtime carries a single ``ObjectGraph`` that starts as the baked
prebake graph and accumulates SAM-detected nodes in flight (enrichment is
ephemeral; never serialized, so every run starts at the prebake seed). No
detection is ever folded into a prior: a detected object is its own row
beside the map feature it sits on, and the only dedup is the tracker's,
across frames. A node's state is derived at read time:

  PRIOR            a map feature the drone has not looked at.
  PRIOR_CONFIRMED  a map feature the drone has looked at: a percept read
                   off its projected footprint (``observation_count > 0``).
  RUNTIME          a detected node.
"""

from __future__ import annotations

from typing import Iterator

from worlds.sws.graph.model import MapObject, ObjectGraph

PRIOR = "prior"
PRIOR_CONFIRMED = "prior_confirmed"
RUNTIME = "runtime"

# How many open-vocab attribute keys to surface per node, ranked by total
# observation count, so the agent context stays bounded under a runaway
# vocabulary.
_TOP_ATTRS_K = 5


def build_confirmed_set(graph: ObjectGraph | None) -> set[str]:
    """Prebake ids the drone has looked at (a percept landed on them)."""
    if graph is None:
        return set()
    return {
        fid
        for fid, node in graph.nodes.items()
        if getattr(node, "provenance", "prebaked") == "prebaked"
        and int(getattr(node, "observation_count", 0) or 0) > 0
    }


def classify_node(node: MapObject, confirmed_set: set[str]) -> str:
    """Return ``PRIOR`` / ``PRIOR_CONFIRMED`` / ``RUNTIME`` for one node."""
    if getattr(node, "provenance", "prebaked") == "detected":
        return RUNTIME
    return PRIOR_CONFIRMED if node.id in confirmed_set else PRIOR


def node_evidence(node: MapObject) -> dict:
    """Read-only perception evidence carried by a node: its top attributes,
    the most-observed ``sam_label``, and its sighting counts."""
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
    """Yield ``(fid, node, provenance_state, evidence)`` over the one graph,
    every node once, in insertion order."""
    if graph is None:
        return
    confirmed = build_confirmed_set(graph)
    for fid, node in graph.nodes.items():
        state = classify_node(node, confirmed)
        yield fid, node, state, (node_evidence(node) if state != PRIOR else {})
