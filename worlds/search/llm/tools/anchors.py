"""Find's spatial filter: the objects related to one or more anchors.

An instruction locates its target by relation to anchors, the reference
objects it names ("the warehouse west of the park"; paper §III-B). Find
takes one anchor id or a list, and any of a footprint relation read off the
graph's edges (``contains``, ``overlaps``, ``adjacent``; a weaker relation
includes the stronger ones), a radius in metres between centroids, and a
compass direction (``worlds.sws.spatial``'s compass: the wedge named and the
one on each side of it). The three compose by AND: a candidate stands in the
relation to, within the radius of and in the direction from every anchor
(:func:`_anchored_candidates`). With a list, a row also carries its
distance, bearing and direction from each anchor. Every anchored row carries
``distance_m``, ``bearing_deg`` and ``cardinal_direction`` from the first
anchor.
"""

from __future__ import annotations

import json as _json
from typing import Any

from worlds.search.llm.tools.context import ToolContext
from worlds.sws.spatial import (
    DIRECTION_GROUPS,
    cardinal_direction,
    compass_direction,
    grid_bearing_deg,
)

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


# The radius an anchor searches within when the call names no relation,
# radius or direction.
_DEFAULT_RADIUS_M = 200.0


def _normalize_anchor_ids(
    ctx: ToolContext, raw: str | list[str] | None
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Resolve ``anchor_feature_id`` to an ordered, deduped tuple of in-graph
    ids, and the ids the graph does not hold.

    Accepts ``None`` / empty (both empty), a single string, or a list of
    strings; both tuples preserve input order.

    Quirk handling: a model's tool-call serialisation under a ``oneOf`` schema
    sometimes encodes the list as a JSON-quoted string
    (``'["a","b"]'`` instead of ``["a","b"]``). When the raw value is a
    string that JSON-decodes to a list of strings, accept that shape too.
    """
    if raw is None:
        return (), ()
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
        return (), ()
    graph = ctx.graph
    keep: list[str] = []
    unknown: list[str] = []
    for a in dict.fromkeys(items):
        (keep if graph and a in graph.nodes else unknown).append(a)
    return tuple(keep), tuple(unknown)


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
) -> list[dict[str, Any]]:
    """The anchor's neighbours in ``relation`` or a stronger one, read off the
    graph's edges in either direction; nearest first, or for ``overlaps``
    the largest overlap first."""
    if not ctx.graph or anchor_id not in ctx.graph.nodes:
        return []
    if relation not in _VALID_RELATIONS:
        return []

    match_relations = _RELATION_INCLUDES[relation]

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
            seen.add(edge.target_id)
            results.append(
                _edge_row(ctx, edge.target_id, edge, anchor_centroid, edge_from_anchor=True)
            )

    # Reverse edges
    for other_id, edge_list in ctx.graph.edges.items():
        if other_id == anchor_id or other_id in seen:
            continue
        for edge in edge_list:
            if edge.target_id == anchor_id and edge.relation in match_relations:
                seen.add(other_id)
                results.append(
                    _edge_row(ctx, other_id, edge, anchor_centroid, edge_from_anchor=False)
                )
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


def _edge_row(
    ctx: ToolContext,
    fid: str,
    edge: Any,
    anchor_centroid: tuple[float, float] | None,
    *,
    edge_from_anchor: bool,
) -> dict[str, Any]:
    """One relation row: the neighbour ``fid``, the edge's relation,
    distance and overlap, and the anchored distance and bearing.

    An edge stored on the anchor (``edge_from_anchor``) also gives its
    directions; one stored on the neighbour points back at the anchor, so
    its directions are not the row's.
    """
    neighbor = ctx.graph.nodes.get(fid)
    entry: dict[str, Any] = {
        "id": fid,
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
    if edge_from_anchor:
        if edge.centroid_direction:
            entry["direction"] = edge.centroid_direction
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
    return entry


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

    # Look up canonical relations from this anchor so a proximity row still
    # names the relation (contains / overlaps / adjacent) the anchor holds
    # to that neighbour.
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


def _anchored_candidates(
    ctx: ToolContext,
    anchors: tuple[str, ...],
    relation: str | None,
    radius_m: float | None,
    direction: str | None,
) -> list[dict[str, Any]]:
    """The rows an anchored Find filters, nearest to the anchors first.

    The set comes from the relation when one is asked (the edges of every
    anchor), else from the radius (``_DEFAULT_RADIUS_M`` when neither a
    radius nor a direction is asked), else from every object; then, on
    every path, a row is kept only within ``radius_m`` of every anchor and
    in ``direction`` from every one, the wedge named or the one on each
    side of it (``DIRECTION_GROUPS``), so a direction means the same with a
    relation as without one. A direction off the compass keeps nothing.
    """
    if relation:
        rows = _spatial_candidates_multi(ctx, anchors, relation)
    elif radius_m is None and direction:
        rows = _every_candidate_multi(ctx, anchors)
    else:
        rows = _proximity_candidates_multi(
            ctx, anchors, _DEFAULT_RADIUS_M if radius_m is None else radius_m
        )
    if radius_m is None and not direction:
        return rows
    allowed = DIRECTION_GROUPS.get(direction.lower()) if direction else None
    if direction and allowed is None:
        return []
    anchor_centroids = [_anchor_centroid(ctx, a) for a in anchors]
    if None in anchor_centroids:
        return []
    cell = float(ctx.cell_size_m)
    kept: list[dict[str, Any]] = []
    for row in rows:
        cand = _anchor_centroid(ctx, row["id"])
        if cand is None:
            continue
        if all(
            (radius_m is None or _centroid_distance_m(arc, cand, cell) <= radius_m)
            and (allowed is None or cardinal_direction(arc[0], arc[1], cand[0], cand[1]) in allowed)
            for arc in anchor_centroids
        ):
            kept.append(row)
    return kept


def _centroid_distance_m(
    a_rc: tuple[float, float], b_rc: tuple[float, float], cell_size_m: float
) -> float:
    """Metres between two grid centroids, measured as ``ObjectGraph.proximity``
    measures them."""
    dr = b_rc[0] - a_rc[0]
    dc = b_rc[1] - a_rc[1]
    return ((dr * dr + dc * dc) ** 0.5) * cell_size_m


def _spatial_candidates_multi(
    ctx: ToolContext,
    anchors: tuple[str, ...],
    relation: str,
) -> list[dict[str, Any]]:
    """Intersection of per-anchor ``_spatial_candidates`` results."""
    if not anchors:
        return []
    per_anchor = [_spatial_candidates(ctx, a, relation) for a in anchors]
    return _intersect_per_anchor(ctx, anchors, per_anchor, drop_anchors=False)


def _proximity_candidates_multi(
    ctx: ToolContext, anchors: tuple[str, ...], radius_m: float
) -> list[dict[str, Any]]:
    """Intersection of per-anchor ``_proximity_candidates`` results, the
    anchors themselves left out (so an anchor does not surface as its own
    neighbour)."""
    if not anchors:
        return []
    per_anchor = [_proximity_candidates(ctx, a, radius_m) for a in anchors]
    return _intersect_per_anchor(ctx, anchors, per_anchor, drop_anchors=True)


def _intersect_per_anchor(
    ctx: ToolContext,
    anchors: tuple[str, ...],
    per_anchor: list[list[dict[str, Any]]],
    *,
    drop_anchors: bool,
) -> list[dict[str, Any]]:
    """The candidates every anchor's list holds, nearest to the anchors on
    average first.

    Each row is the first anchor's, with any field it lacks taken from the
    other anchors' rows, plus its distance, bearing and direction from each
    anchor.
    """
    if not all(per_anchor):
        return []
    by_id_each: list[dict[str, dict[str, Any]]] = [
        {c["id"]: c for c in lst if c.get("id")} for lst in per_anchor
    ]
    common: set[str] = set(by_id_each[0].keys())
    if drop_anchors:
        common -= set(anchors)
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


def _every_candidate_multi(
    ctx: ToolContext, anchors: tuple[str, ...]
) -> list[dict[str, Any]]:
    """Every object but the anchors, each placed from every anchor, nearest
    to the anchors on average first: the set a direction alone filters.
    ``search_features``'s provenance post-pass tags every row.
    """
    if not anchors or not ctx.graph:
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
        _stamp_anchor_relation(entry, anchor_centroids[anchors[0]], cand_rc, ctx.cell_size_m)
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
    bearing = round(grid_bearing_deg((sr, sc), (tr, tc)), 1)
    entry["bearing_deg"] = bearing
    cardinal = entry.get("direction") or compass_direction(bearing)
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
        bearing = round(grid_bearing_deg(arc, cand_centroid), 1)
        bearing_by[aid] = bearing
        cardinal_by[aid] = compass_direction(bearing)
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
