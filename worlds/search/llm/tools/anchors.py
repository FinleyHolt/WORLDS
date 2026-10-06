"""Find's spatial filter: the objects related to one or more anchors.

An instruction locates its target by relation to anchors, the reference
objects it names ("the warehouse west of the park"; paper §III-B). Find
takes one anchor id or a list, and a footprint relation read off the graph's
edges (``contains``, ``overlaps``, ``adjacent``; a weaker relation includes
the stronger ones), a radius in metres between centroids, or a compass
direction (``geometry``). With a list, a candidate must satisfy the
constraint against every anchor, and its row also carries its distance,
bearing and direction from each anchor. Every anchored row carries
``distance_m``, ``bearing_deg`` and ``cardinal_direction`` from the first
anchor.
"""

from __future__ import annotations

import json as _json
import logging
from typing import Any

from worlds.search.llm.tools.context import ToolContext
from worlds.search.llm.tools.geometry import (
    _DIRECTION_GROUP_FOR_WEDGE,
    _bearing_to_direction,
    _centroid_bearing_deg,
)
from worlds.sws.spatial import cardinal_direction as _cardinal_direction

_log = logging.getLogger(__name__)


_VALID_RELATIONS = {
    "contains",
    "overlaps",
    "adjacent",
}


# Hierarchy: contains > overlaps > adjacent.
# Querying a weaker tier includes all stronger tiers.
_RELATION_INCLUDES: dict[str, set[str]] = {
    "adjacent": {"adjacent", "overlaps", "contains"},
    "overlaps": {"overlaps", "contains"},
    "contains": {"contains"},
}


_DIRECTION_GROUPS: dict[str, set[str]] = {
    "north": {"north", "northeast", "northwest"},
    "south": {"south", "southeast", "southwest"},
    "east": {"east", "northeast", "southeast"},
    "west": {"west", "northwest", "southwest"},
}


def _normalize_anchor_ids(
    ctx: ToolContext, raw: str | list[str] | None
) -> tuple[str, ...]:
    """Resolve ``anchor_feature_id`` to an ordered, deduped tuple of in-graph ids.

    Accepts ``None`` / empty (returns ``()``), a single string, or a list of
    strings. Anchors not present in ``ctx.graph.nodes`` are dropped with a
    single logger warning per call; the remaining ids preserve input order.

    Quirk handling: a model's tool-call serialisation under a ``oneOf`` schema
    sometimes encodes the list as a JSON-quoted string
    (``'["a","b"]'`` instead of ``["a","b"]``). When the raw value is a
    string that JSON-decodes to a list of strings, accept that shape too.
    """
    if raw is None:
        return ()
    if isinstance(raw, str):
        stripped = raw.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            try:
                decoded = _json.loads(stripped)
            except (ValueError, TypeError):
                decoded = None
            if isinstance(decoded, list) and all(
                isinstance(x, str) and x for x in decoded
            ):
                items = list(decoded)
            else:
                items = [raw]
        else:
            items = [raw]
    elif isinstance(raw, list):
        items = [a for a in raw if isinstance(a, str) and a]
    else:
        return ()
    if not items:
        return ()
    graph = ctx.graph
    keep: list[str] = []
    dropped: list[str] = []
    seen: set[str] = set()
    for a in items:
        if a in seen:
            continue
        seen.add(a)
        if graph and a in graph.nodes:
            keep.append(a)
        else:
            dropped.append(a)
    if dropped:
        _log.warning("search_features: dropping unknown anchor id(s) %s", dropped)
    return tuple(keep)


def _anchor_centroid(ctx: ToolContext, fid: str) -> tuple[float, float] | None:
    """Read ``(row, col)`` of ``fid`` from the world-state graph."""
    g = ctx.graph
    if g is None:
        return None
    node = g.nodes.get(fid)
    if node is not None and getattr(node, "centroid", None):
        try:
            return float(node.centroid[0]), float(node.centroid[1])
        except (TypeError, ValueError, IndexError):
            return None
    return None


def _spatial_candidates(
    ctx: ToolContext,
    anchor_id: str,
    relation: str,
    direction: str | None = None,
) -> list[dict[str, Any]]:
    """Generate candidates from spatial graph edges (reuses search_spatial logic)."""
    if not ctx.graph or anchor_id not in ctx.graph.nodes:
        return []
    if relation not in _VALID_RELATIONS:
        return []

    match_relations = _RELATION_INCLUDES[relation]
    dir_filter: set[str] | None = None
    if direction:
        d = direction.lower()
        dir_filter = _DIRECTION_GROUPS.get(d, {d})

    anchor_node = ctx.graph.nodes.get(anchor_id)
    anchor_centroid: tuple[float, float] | None = (
        (float(anchor_node.centroid[0]), float(anchor_node.centroid[1]))
        if anchor_node is not None and getattr(anchor_node, "centroid", None)
        else None
    )

    results: list[dict[str, Any]] = []
    seen: set[str] = set()

    # Forward edges
    for edge in ctx.graph.edges.get(anchor_id, []):
        if edge.relation in match_relations and edge.target_id not in seen:
            edge_dir = edge.centroid_direction or edge.avs_direction
            if dir_filter and (not edge_dir or edge_dir not in dir_filter):
                continue
            seen.add(edge.target_id)
            neighbor = ctx.graph.nodes.get(edge.target_id)
            entry: dict[str, Any] = {
                "id": edge.target_id,
                "category": neighbor.class_name if neighbor else "unknown",
                "relation": edge.relation,
                "distance_m": edge.centroid_distance_m,
            }
            if neighbor:
                entry["cell_count"] = neighbor.cell_count
                if neighbor.geo:
                    entry["geo"] = list(neighbor.geo)
            if neighbor and neighbor.name:
                entry["name"] = neighbor.name
            if edge.centroid_direction:
                entry["direction"] = edge.centroid_direction
            if edge.avs_direction and edge.avs_direction != edge.centroid_direction:
                entry["avs_direction"] = edge.avs_direction
                if edge.avs_confidence is not None:
                    entry["avs_confidence"] = edge.avs_confidence
            if edge.overlap_fraction is not None:
                entry["overlap_fraction"] = edge.overlap_fraction
                entry["overlap_quality"] = _classify_crossing(edge.overlap_fraction)
            cand_centroid = (
                (float(neighbor.centroid[0]), float(neighbor.centroid[1]))
                if neighbor is not None and getattr(neighbor, "centroid", None)
                else None
            )
            _stamp_anchor_relation(
                entry, anchor_centroid, cand_centroid, ctx.cell_size_m
            )
            results.append(entry)

    # Reverse edges
    for other_id, edge_list in ctx.graph.edges.items():
        if other_id == anchor_id or other_id in seen:
            continue
        for edge in edge_list:
            if edge.target_id == anchor_id and edge.relation in match_relations:
                if dir_filter:
                    fwd_dir = None
                    for fwd in ctx.graph.edges.get(anchor_id, []):
                        if (
                            fwd.target_id == other_id
                            and fwd.relation in match_relations
                        ):
                            fwd_dir = fwd.centroid_direction or fwd.avs_direction
                            break
                    if not fwd_dir or fwd_dir not in dir_filter:
                        break
                seen.add(other_id)
                neighbor = ctx.graph.nodes.get(other_id)
                entry = {
                    "id": other_id,
                    "category": neighbor.class_name if neighbor else "unknown",
                    "relation": edge.relation,
                    "distance_m": edge.centroid_distance_m,
                }
                if neighbor:
                    entry["cell_count"] = neighbor.cell_count
                    if neighbor.geo:
                        entry["geo"] = list(neighbor.geo)
                if neighbor and neighbor.name:
                    entry["name"] = neighbor.name
                if edge.overlap_fraction is not None:
                    entry["overlap_fraction"] = edge.overlap_fraction
                    entry["overlap_quality"] = _classify_crossing(edge.overlap_fraction)
                cand_centroid = (
                    (float(neighbor.centroid[0]), float(neighbor.centroid[1]))
                    if neighbor is not None and getattr(neighbor, "centroid", None)
                    else None
                )
                _stamp_anchor_relation(
                    entry, anchor_centroid, cand_centroid, ctx.cell_size_m
                )
                results.append(entry)
                break

    # Surface tags on overlap/contains results
    if relation in ("overlaps", "contains"):
        for entry in results:
            neighbor = ctx.graph.nodes.get(entry["id"])
            if neighbor and neighbor.tags:
                entry["tags"] = dict(neighbor.tags)

    if relation == "overlaps":
        results.sort(key=lambda r: -r.get("overlap_fraction", 0.0))
    else:
        results.sort(
            key=lambda r: (
                r["distance_m"] if r["distance_m"] is not None else float("inf")
            )
        )

    return results


def _proximity_candidates(
    ctx: ToolContext, anchor_id: str, radius_m: float
) -> list[dict[str, Any]]:
    """Find graph nodes whose centroid is within ``radius_m`` of ``anchor_id``.

    Edge storage holds no ``relation=null`` proximity edges; this
    function drives every search-proximity request through
    :meth:`ObjectGraph.proximity`, which lazily builds a centroid
    KD-tree on first call and reuses it until the next mutation.

    The returned shape is preserved for ``search_features``: each entry
    carries id / category / distance_m / direction plus opportunistic
    name / geo / cell_count / relation fields. Canonical relations
    (``contains`` / ``overlaps`` / ``adjacent``) are looked up from the
    edge dict by anchor → neighbour and folded in when present.
    """
    graph = ctx.graph
    if not graph or anchor_id not in graph.nodes:
        return []

    anchor_node = graph.nodes.get(anchor_id)
    anchor_centroid: tuple[float, float] | None = (
        (float(anchor_node.centroid[0]), float(anchor_node.centroid[1]))
        if anchor_node is not None and getattr(anchor_node, "centroid", None)
        else None
    )

    # Look up canonical relations from this anchor so the proximity result
    # can still surface "this neighbour also contains/overlaps/adjacent us"
    # for the rerank/scout pipeline.
    rel_by_target: dict[str, Any] = {}
    for edge in graph.edges.get(anchor_id, []):
        if edge.relation is not None:
            rel_by_target[edge.target_id] = edge

    results: list[dict[str, Any]] = []
    for hit in graph.proximity(anchor_id, max_m=radius_m):
        nfid = hit["neighbor_id"]
        neighbor = graph.nodes.get(nfid)
        if neighbor is None:
            continue
        entry: dict[str, Any] = {
            "id": nfid,
            "category": hit.get("category", neighbor.class_name),
            "distance_m": hit["distance_m"],
        }
        entry["cell_count"] = neighbor.cell_count
        if neighbor.geo:
            entry["geo"] = list(neighbor.geo)
        if neighbor.name:
            entry["name"] = neighbor.name
        if hit.get("direction"):
            entry["direction"] = hit["direction"]
        # Surface a canonical relation if one exists from anchor → neighbour.
        cedge = rel_by_target.get(nfid)
        if cedge is not None:
            entry["relation"] = cedge.relation
            if cedge.avs_direction and cedge.avs_direction != hit.get("direction"):
                entry["avs_direction"] = cedge.avs_direction
                if cedge.avs_confidence is not None:
                    entry["avs_confidence"] = cedge.avs_confidence
        else:
            entry["relation"] = None
        cand_centroid = (
            (float(neighbor.centroid[0]), float(neighbor.centroid[1]))
            if getattr(neighbor, "centroid", None)
            else None
        )
        _stamp_anchor_relation(entry, anchor_centroid, cand_centroid, ctx.cell_size_m)
        results.append(entry)

    return results


def _spatial_candidates_multi(
    ctx: ToolContext,
    anchors: tuple[str, ...],
    relation: str,
    direction: str | None = None,
) -> list[dict[str, Any]]:
    """Intersection of per-anchor ``_spatial_candidates`` results."""
    if not anchors:
        return []
    per_anchor = [_spatial_candidates(ctx, a, relation, direction) for a in anchors]
    if not all(per_anchor):
        return []
    by_id_each: list[dict[str, dict[str, Any]]] = [
        {c["id"]: c for c in lst if c.get("id")} for lst in per_anchor
    ]
    common: set[str] = set(by_id_each[0].keys())
    for other in by_id_each[1:]:
        common &= other.keys()
    if not common:
        return []
    primary = by_id_each[0]
    anchor_centroids: dict[str, tuple[float, float]] = {}
    for a in anchors:
        rc = _anchor_centroid(ctx, a)
        if rc is not None:
            anchor_centroids[a] = rc
    results: list[dict[str, Any]] = []
    # By id, so a distance tie sorts the same in every process: ``common`` is
    # a set of strings, whose order the interpreter's hash seed decides.
    for cid in sorted(common):
        entry = dict(primary[cid])
        for other in by_id_each[1:]:
            entry = _merge_candidate_entries(entry, other.get(cid, {}))
        cand_centroid = _anchor_centroid(ctx, cid)
        if cand_centroid is not None:
            _stamp_multi_anchor_relations(
                entry, anchor_centroids, cand_centroid, float(ctx.cell_size_m)
            )
        results.append(entry)
    results.sort(key=_mean_anchor_distance_key)
    return results


def _proximity_candidates_multi(
    ctx: ToolContext, anchors: tuple[str, ...], radius_m: float
) -> list[dict[str, Any]]:
    """Intersection of per-anchor ``_proximity_candidates`` results."""
    if not anchors:
        return []
    per_anchor = [_proximity_candidates(ctx, a, radius_m) for a in anchors]
    if not all(per_anchor):
        return []
    by_id_each: list[dict[str, dict[str, Any]]] = [
        {c["id"]: c for c in lst if c.get("id")} for lst in per_anchor
    ]
    # Also intersect candidate ids with the anchor set removed (so anchors
    # don't surface as their own neighbours).
    anchor_set = set(anchors)
    common: set[str] = set(by_id_each[0].keys()) - anchor_set
    for other in by_id_each[1:]:
        common &= other.keys()
    if not common:
        return []
    primary = by_id_each[0]
    anchor_centroids: dict[str, tuple[float, float]] = {}
    for a in anchors:
        rc = _anchor_centroid(ctx, a)
        if rc is not None:
            anchor_centroids[a] = rc
    results: list[dict[str, Any]] = []
    # By id, so a distance tie sorts the same in every process: ``common`` is
    # a set of strings, whose order the interpreter's hash seed decides.
    for cid in sorted(common):
        entry = dict(primary[cid])
        for other in by_id_each[1:]:
            entry = _merge_candidate_entries(entry, other.get(cid, {}))
        cand_centroid = _anchor_centroid(ctx, cid)
        if cand_centroid is not None:
            _stamp_multi_anchor_relations(
                entry, anchor_centroids, cand_centroid, float(ctx.cell_size_m)
            )
        results.append(entry)
    results.sort(key=_mean_anchor_distance_key)
    return results


def _direction_candidates_multi(
    ctx: ToolContext, anchors: tuple[str, ...], direction: str
) -> list[dict[str, Any]]:
    """Candidates that sit in ``direction`` from EVERY anchor in the list.

    Direction tolerance matches the rest of the tool surface: the requested
    wedge plus its two adjacent 8-way wedges (``_DIRECTION_GROUP_FOR_WEDGE``).
    Enumerates over the one world-state graph; ``search_features``'s
    provenance post-pass tags every row.
    """
    if not anchors or not ctx.graph:
        return []
    d = direction.lower()
    allowed = _DIRECTION_GROUP_FOR_WEDGE.get(d)
    if allowed is None:
        return []
    anchor_centroids: dict[str, tuple[float, float]] = {}
    for a in anchors:
        rc = _anchor_centroid(ctx, a)
        if rc is None:
            return []  # any unresolvable anchor => no intersection
        anchor_centroids[a] = rc
    anchor_set = set(anchors)
    results: list[dict[str, Any]] = []
    for fid, node in ctx.graph.nodes.items():
        if fid in anchor_set:
            continue
        centroid = getattr(node, "centroid", None)
        if not centroid:
            continue
        try:
            cr = float(centroid[0])
            cc = float(centroid[1])
        except (TypeError, ValueError, IndexError):
            continue
        cand_rc = (cr, cc)
        ok = True
        for arc in anchor_centroids.values():
            observed = _cardinal_direction(arc[0], arc[1], cr, cc, n_ways=8)
            if observed not in allowed:
                ok = False
                break
        if not ok:
            continue
        entry: dict[str, Any] = {
            "id": fid,
            "category": node.class_name,
            "cell_count": node.cell_count,
        }
        if node.name:
            entry["name"] = node.name
        if node.geo:
            entry["geo"] = list(node.geo)
        _stamp_multi_anchor_relations(entry, anchor_centroids, cand_rc, ctx.cell_size_m)
        # Singular case: still stamp the scalar fields so the row looks like
        # any other anchored result.
        if len(anchor_centroids) == 1:
            only_arc = next(iter(anchor_centroids.values()))
            _stamp_anchor_relation(entry, only_arc, cand_rc, ctx.cell_size_m)
        else:
            primary_arc = anchor_centroids[anchors[0]]
            _stamp_anchor_relation(entry, primary_arc, cand_rc, ctx.cell_size_m)
        results.append(entry)
    results.sort(key=_mean_anchor_distance_key)
    return results


def _merge_candidate_entries(
    primary: dict[str, Any], extra: dict[str, Any]
) -> dict[str, Any]:
    """Merge a candidate dict from a secondary anchor into the primary entry.

    Only adds keys missing on the primary so the primary anchor's scalar
    ``distance_m`` / ``direction`` / ``relation`` stay authoritative.
    """
    merged = dict(primary)
    for k, v in extra.items():
        if k not in merged or merged[k] is None:
            merged[k] = v
    return merged


def _stamp_anchor_relation(
    entry: dict[str, Any],
    anchor_centroid: tuple[float, float] | None,
    cand_centroid: tuple[float, float] | None,
    cell_size_m: float,
) -> None:
    """Ensure ``entry`` carries ``distance_m`` + ``bearing_deg`` +
    ``cardinal_direction`` for an anchored search hit.

    The candidate paths inside ``search_features`` already stamp
    ``distance_m`` and (sometimes) ``direction`` from edge / proximity
    metadata; this helper fills the bearing and the cardinal-name alias
    consistently across all three paths so the reasoner always reads the
    same primitive shape.
    """
    if anchor_centroid is None or cand_centroid is None:
        return
    try:
        sr, sc = float(anchor_centroid[0]), float(anchor_centroid[1])
        tr, tc = float(cand_centroid[0]), float(cand_centroid[1])
    except (TypeError, ValueError, IndexError):
        return
    if entry.get("distance_m") is None:
        dr = tr - sr
        dc = tc - sc
        entry["distance_m"] = round(((dr * dr + dc * dc) ** 0.5) * cell_size_m, 1)
    bearing = _centroid_bearing_deg((sr, sc), (tr, tc))
    entry["bearing_deg"] = bearing
    cardinal = entry.get("direction") or _bearing_to_direction(bearing)
    entry["cardinal_direction"] = cardinal


def _stamp_multi_anchor_relations(
    entry: dict[str, Any],
    anchor_centroids: dict[str, tuple[float, float]],
    cand_centroid: tuple[float, float],
    cell_size_m: float,
) -> None:
    """Fill ``*_by_anchor`` dicts on ``entry`` for the multi-anchor case.

    Only called when ``len(anchor_centroids) > 1``. Singular case uses
    ``_stamp_anchor_relation`` against the lone anchor.
    """
    if len(anchor_centroids) <= 1:
        return
    dist_by: dict[str, float] = {}
    bearing_by: dict[str, float] = {}
    cardinal_by: dict[str, str] = {}
    for aid, arc in anchor_centroids.items():
        dr = cand_centroid[0] - arc[0]
        dc = cand_centroid[1] - arc[1]
        dist_by[aid] = round(((dr * dr + dc * dc) ** 0.5) * cell_size_m, 1)
        bearing = _centroid_bearing_deg(arc, cand_centroid)
        bearing_by[aid] = bearing
        cardinal_by[aid] = _bearing_to_direction(bearing)
    entry["distance_m_by_anchor"] = dist_by
    entry["bearing_deg_by_anchor"] = bearing_by
    entry["cardinal_direction_by_anchor"] = cardinal_by


def _mean_anchor_distance_key(entry: dict[str, Any]) -> float:
    """Sort key: mean of ``distance_m_by_anchor`` when present, else scalar."""
    by = entry.get("distance_m_by_anchor")
    if isinstance(by, dict) and by:
        try:
            return sum(float(v) for v in by.values()) / len(by)
        except (TypeError, ValueError):
            pass
    d = entry.get("distance_m")
    if d is None:
        return float("inf")
    try:
        return float(d)
    except (TypeError, ValueError):
        return float("inf")


def _classify_crossing(frac: float) -> str:
    """Classify crossing quality from overlap_fraction."""
    if frac > 0.3:
        return "full"
    elif frac > 0.05:
        return "partial"
    return "incidental"
