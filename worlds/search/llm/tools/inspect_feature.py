"""Inspect (``get_feature_context``): the stored information for one object.

Paper §III-B: Inspect returns the stored information for one identifier,
including attributes, neighbouring objects with distances and bearings,
relations, and observation context, which the Reasoners use to compare
candidates. The result holds, in this order:

- identity: id, name, class, tags, source and provenance state, grid
  centroid and world position, size and orientation;
- relations: the graph's footprint relations to other objects, bucketed by
  ``contains`` / ``overlaps`` / ``adjacent``, each bucket capped;
- extent: the mask's long and short extent, and for an oriented object its
  long axis, short sides and two ends;
- neighbours, each on request: those within a radius (``within_m``), named
  ones (``related_to``), those off each short side, and every nearby object
  placed in a frame of reference (``frame_facing``);
- observation context: the object's geo position and its place in the
  drone's body frame.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Sequence

from worlds.search.llm.tools.context import ToolContext
from worlds.search.llm.tools.geometry import (
    _DIRECTION_GROUP_FOR_WEDGE,
    _bearing_to_direction,
)
from worlds.sws.graph.mask_cache import get_mask_cache
from worlds.sws.graph.model import SpatialEdge
from worlds.sws.graph.provenance import classify_node
from worlds.sws.spatial import oriented_frame, project_in_frame, row_sign

_log = logging.getLogger(__name__)


_CANONICAL_RELATIONS: tuple[str, ...] = ("contains", "overlaps", "adjacent")
_GFC_BUCKET_CAP = 50
_GFC_RELATED_TO_RADIUS_DEFAULT_M = 200.0
_GFC_RELATED_TO_RADIUS_CAP_M = 500.0
_GFC_WITHIN_TOP_K_DEFAULT = 20
_GFC_SHORT_SIDE_RADIUS_M = 100.0
_GFC_SHORT_SIDE_PER_SIDE_CAP = 25
# Frame-fold neighbour pull: bounded so the projected list cannot blow
# the tool size cap on its own.
_GFC_FRAME_RADIUS_M = 150.0
_GFC_FRAME_MAX = 40
_CARDINAL_BEARING_DEG: dict[str, float] = {
    "north": 0.0,
    "northeast": 45.0,
    "east": 90.0,
    "southeast": 135.0,
    "south": 180.0,
    "southwest": 225.0,
    "west": 270.0,
    "northwest": 315.0,
}


def get_feature_context(
    ctx: ToolContext,
    feature_id: str,
    *,
    include_relations: list[str] | None = None,
    within_m: float | None = None,
    within_top_k: int | None = None,
    within_categories: list[str] | None = None,
    related_to: list[str] | None = None,
    related_to_radius_m: float | None = None,
    include_short_side_neighbors: bool | None = None,
    frame_facing: str | None = None,
) -> dict[str, Any]:
    """Get a feature's metadata and spatial relations.

    Default returns only canonical relations (contains / overlaps / adjacent).
    Proximity edges are opt-in via ``within_m`` and capped by ``within_top_k``.
    Targeted neighbour lookup is via ``related_to`` (id or name). Short-side
    neighbour bucketing is opt-in via ``include_short_side_neighbors``.
    """
    node = ctx.graph.nodes.get(feature_id) if ctx.graph else None
    edges_source = ctx.graph if node is not None else None
    if node is None or edges_source is None:
        return {"error": f"Feature '{feature_id}' not found"}

    if include_relations is None:
        include_set = set(_CANONICAL_RELATIONS)
    else:
        include_set = {r for r in include_relations if r in _CANONICAL_RELATIONS}
        if not include_set:
            include_set = set(_CANONICAL_RELATIONS)

    edges = edges_source.edges.get(feature_id, [])
    nodes = edges_source.nodes
    buckets: dict[str, list[dict[str, Any]]] = {r: [] for r in _CANONICAL_RELATIONS}
    edge_to_target: dict[str, SpatialEdge] = {}
    # The bake / runtime emit only canonical-relation edges.
    # Centroid-distance proximity flows through ``edges_source.proximity()``
    # below (within_m and short_side_neighbors branches). Any leftover
    # ``relation is None`` entry on an in-flight graph is silently ignored
    # here so the canonical bucketing stays clean.
    for edge in edges:
        edge_to_target[edge.target_id] = edge
        neighbor = nodes.get(edge.target_id)
        if edge.relation in _CANONICAL_RELATIONS:
            buckets[edge.relation].append(_gfc_canonical_entry(edge, neighbor))

    bucket_truncations: dict[str, dict[str, Any]] = {}
    relations_out: dict[str, list[dict[str, Any]]] = {}
    for r in _CANONICAL_RELATIONS:
        if r not in include_set:
            continue
        items = buckets[r]
        items.sort(
            key=lambda x: (
                _gfc_distance_key(x),
                -(float(x.get("overlap_fraction") or 0.0)),
            )
        )
        if len(items) > _GFC_BUCKET_CAP:
            _log.warning(
                "get_feature_context: %s bucket truncated %d -> %d for feature %s",
                r,
                len(items),
                _GFC_BUCKET_CAP,
                feature_id,
            )
            bucket_truncations[r] = {
                "shown": _GFC_BUCKET_CAP,
                "total": len(items),
                "hint": (
                    "Re-call with related_to=[<id-or-name>] to inspect "
                    "items beyond the cap."
                ),
            }
            items = items[:_GFC_BUCKET_CAP]
        relations_out[r] = items

    tags = node.tags or {}
    source_tier = tags.get("source_tier")
    if source_tier is None:
        source_tier = (
            "osm_prebake"
            if getattr(node, "provenance", "prebaked") == "prebaked"
            else "runtime_detection"
        )
    # Convert the (row, col) grid centroid into world (x_m, y_m) so the
    # reasoner's tour-plan poses can target the feature in the same
    # coordinate frame they will fly in. Without ``world_xy`` the reasoner
    # otherwise writes grid integers into the pose field thinking they
    # are world metres (e.g. grid centroid (124, 89) ends up as
    # pose=(x=124, y=89) when the world coordinate is (388.7, 262.6)).
    cell = float(ctx.cell_size_m) if ctx.cell_size_m else 0.0
    ox, oy = ctx.tile_origin_xy
    world_xy: list[float] | None = None
    if cell > 0:
        try:
            row, col = float(node.centroid[0]), float(node.centroid[1])
            world_xy = [
                round(float(ox) + (col + 0.5) * cell, 2),
                round(float(oy) + (row + 0.5) * cell, 2),
            ]
        except (TypeError, ValueError, IndexError):
            world_xy = None
    result: dict[str, Any] = {
        "id": node.id,
        "name": node.name,
        "category": node.class_name,
        "tags": tags,
        "source_tier": source_tier,
        "provenance_state": classify_node(node, ctx._prebake_confirmed),
        # Grid-cell centroid is retained in the payload; the reasoner
        # uses ``world_xy`` when placing tour-plan poses.
        "centroid": list(node.centroid),
        "world_xy": world_xy,
        "cell_count": node.cell_count,
        "orientation": node.orientation,
        "orientation_confidence": node.orientation_confidence,
        "relations": relations_out,
    }
    # Long × short extent in metres, derived from the cached mask. An
    # AABB (``bbox``) is deliberately not exposed: it is a Goodhart for
    # thin diagonals, where a building's tight bbox swallows unrelated
    # detections via edge-distance measures. ``cells_extent_m`` reports
    # the principal-axis extents of the actual mask, which the reasoner
    # uses for size-aware reasoning without AABB semantics.
    cache = get_mask_cache(ctx.graph) if ctx.graph is not None else None
    if cache is not None and node.id in cache:
        extent = cache.long_short_extent_m(node.id)
        result["cells_extent_m"] = [
            round(float(extent[0]), 1),
            round(float(extent[1]), 1),
        ]
    # No natural-language description is surfaced: per the CityNav protocol
    # (Lee et al. 2024/2025) the agent receives one description per episode
    # (the operator instruction), and a node carries none.
    # Long-axis derivations are cheap and small (4 scalars + 2 strings); always
    # emit them when the node is oriented so the resolver can pick a DIR for
    # exterior:DIR:REACH without re-deriving bearings.
    short_a_dir: str | None = None
    short_b_dir: str | None = None
    if node.orientation is not None:
        long_bearing = float(node.orientation) % 180.0
        short_a = (long_bearing + 90.0) % 360.0
        short_b = (short_a + 180.0) % 360.0
        short_a_dir = _bearing_to_direction(short_a)
        short_b_dir = _bearing_to_direction(short_b)
        result["long_axis_bearing"] = round(long_bearing, 1)
        result["short_side_bearings"] = [round(short_a, 1), round(short_b, 1)]
        result["long_axis_direction"] = _bearing_to_direction(long_bearing)
        result["short_side_directions"] = [short_a_dir, short_b_dir]
        # The two ends of a long feature, in world metres: a road's
        # terminus and its far end, a long building's two ends.
        pts_rc = [(b[0], b[1]) for b in (node.boundary or []) if len(b) >= 2]
        if not pts_rc and node.bbox is not None:
            r0, c0, r1, c1 = node.bbox
            pts_rc = [(r0, c0), (r0, c1), (r1, c0), (r1, c1)]
        ends = axis_ends_rc(pts_rc, long_bearing) if cell > 0 else None
        if ends is not None:
            result["ends_xy"] = [
                [round(float(ox) + (c + 0.5) * cell, 1), round(float(oy) + (r + 0.5) * cell, 1)]
                for r, c in ends
            ]

    cell_size_m = float(ctx.cell_size_m)
    try:
        my_r = float(node.centroid[0])
        my_c = float(node.centroid[1])
    except (TypeError, ValueError, IndexError, AttributeError):
        my_r, my_c = 0.0, 0.0

    if within_m is not None:
        try:
            within_m_f = float(within_m)
        except (TypeError, ValueError):
            within_m_f = 0.0
        try:
            top_k_i = (
                int(within_top_k)
                if within_top_k is not None
                else _GFC_WITHIN_TOP_K_DEFAULT
            )
        except (TypeError, ValueError):
            top_k_i = _GFC_WITHIN_TOP_K_DEFAULT
        if top_k_i < 0:
            top_k_i = 0
        # Proximity comes from the lazy KD-tree query API on
        # ObjectGraph rather than from iterating relation=null edges
        # (which the bake does not emit).
        prox_hits = (
            edges_source.proximity(
                feature_id,
                max_m=within_m_f,
                top_k=(top_k_i if top_k_i > 0 else None),
                categories=within_categories,
            )
            if top_k_i > 0
            else []
        )
        # Re-key from {neighbor_id} to {neighbor} for the model's contract;
        # keep distance_m, direction, name, category as-is.
        result["proximity"] = [
            {
                "neighbor": h["neighbor_id"],
                **{k: v for k, v in h.items() if k != "neighbor_id"},
            }
            for h in prox_hits
        ]

    if related_to:
        try:
            radius_f = (
                float(related_to_radius_m)
                if related_to_radius_m is not None
                else _GFC_RELATED_TO_RADIUS_DEFAULT_M
            )
        except (TypeError, ValueError):
            radius_f = _GFC_RELATED_TO_RADIUS_DEFAULT_M
        radius_f = min(_GFC_RELATED_TO_RADIUS_CAP_M, max(0.0, radius_f))
        # Build a case-insensitive name index once for fallback lookup.
        name_index: dict[str, list[str]] = {}
        for nid, n in nodes.items():
            nm = getattr(n, "name", None)
            if nm:
                name_index.setdefault(str(nm).strip().lower(), []).append(nid)
        related_out: dict[str, dict[str, Any]] = {}
        for q in related_to:
            if not isinstance(q, str):
                continue
            target_fid = _gfc_resolve_related_query(
                q,
                nodes=nodes,
                name_index=name_index,
                self_centroid=(my_r, my_c),
                cell_size_m=cell_size_m,
                radius_m=radius_f,
            )
            if target_fid is None:
                related_out[q] = {"error": "not found"}
                continue
            tnode = nodes.get(target_fid)
            edge = edge_to_target.get(target_fid)
            entry: dict[str, Any] = {"neighbor_id": target_fid}
            if tnode is not None and getattr(tnode, "name", None):
                entry["name"] = tnode.name
            if tnode is not None and getattr(tnode, "class_name", None):
                entry["category"] = tnode.class_name
            if edge is not None:
                entry["relation"] = edge.relation
                if edge.centroid_distance_m is not None:
                    entry["distance_m"] = edge.centroid_distance_m
                if edge.centroid_direction:
                    entry["direction"] = edge.centroid_direction
                if edge.overlap_fraction is not None:
                    entry["overlap_fraction"] = edge.overlap_fraction
            elif tnode is not None:
                # Compute centroid distance/direction on the fly when no edge
                # exists (e.g. cross-tile fallback). Mirrors builder atan2(-dr, dc).
                try:
                    cr = float(tnode.centroid[0])
                    cc = float(tnode.centroid[1])
                except (TypeError, ValueError, IndexError, AttributeError):
                    cr, cc = my_r, my_c
                dr = cr - my_r
                dc = cc - my_c
                entry["relation"] = None
                entry["distance_m"] = round(
                    ((dr * dr + dc * dc) ** 0.5) * cell_size_m, 1
                )
                # angle in math convention (CCW from east, +y up = -dr); map to
                # 8-cardinal name via the same table the builder uses.
                angle_rad = math.atan2(-row_sign() * dr, dc)
                # Compass bearing: N=0, E=90, S=180, W=270.
                bearing = (90.0 - math.degrees(angle_rad)) % 360.0
                entry["direction"] = _bearing_to_direction(bearing)
            related_out[q] = entry
        result["related"] = related_out

    if include_short_side_neighbors and short_a_dir and short_b_dir:
        side_neighbours: dict[str, list[dict[str, Any]]] = {
            short_a_dir: [],
            short_b_dir: [],
        }
        # Pull from canonical buckets first, then proximity edges (capped by
        # the same short-side radius). Proximity edges only reach here when the
        # caller opted in to short_side_neighbors; they are NOT exposed by
        # default.
        candidate_pool: list[dict[str, Any]] = []
        for items in relations_out.values():
            candidate_pool.extend(items)
        # Pull short-side proximity neighbours from the lazy KD-tree
        # query API rather than relation=null edges (which are not
        # stored). Bounded by ``_GFC_SHORT_SIDE_RADIUS_M``.
        for hit in edges_source.proximity(feature_id, max_m=_GFC_SHORT_SIDE_RADIUS_M):
            if not hit.get("direction"):
                continue
            candidate_pool.append(
                {
                    "neighbor": hit["neighbor_id"],
                    **{k: v for k, v in hit.items() if k != "neighbor_id"},
                }
            )
        for rel in candidate_pool:
            rd = rel.get("direction")
            if not rd:
                continue
            if rd in _DIRECTION_GROUP_FOR_WEDGE.get(short_a_dir, set()):
                side_neighbours[short_a_dir].append(rel)
            elif rd in _DIRECTION_GROUP_FOR_WEDGE.get(short_b_dir, set()):
                side_neighbours[short_b_dir].append(rel)
        for k, v in list(side_neighbours.items()):
            v.sort(key=_gfc_distance_key)
            side_neighbours[k] = v[:_GFC_SHORT_SIDE_PER_SIDE_CAP]
        result["short_side_neighbors"] = side_neighbours

    if frame_facing is not None:
        fkey = str(frame_facing).strip()
        low = fkey.lower()
        facing_rc: tuple[float, float] | None = None
        facing_ref: str | None = None
        forced_forward: float | None = None
        if low in _CARDINAL_BEARING_DEG:
            forced_forward = _CARDINAL_BEARING_DEG[low]
            facing_ref = low
        elif fkey:
            fid: str | None = fkey if fkey in nodes else None
            if fid is None:
                name_index_f: dict[str, list[str]] = {}
                for nid, n in nodes.items():
                    nm = getattr(n, "name", None)
                    if nm:
                        name_index_f.setdefault(str(nm).strip().lower(), []).append(nid)
                fid = _gfc_resolve_related_query(
                    fkey,
                    nodes=nodes,
                    name_index=name_index_f,
                    self_centroid=(my_r, my_c),
                    cell_size_m=cell_size_m,
                    radius_m=_GFC_RELATED_TO_RADIUS_CAP_M,
                )
            if fid is not None:
                fn = nodes.get(fid)
                try:
                    facing_rc = (float(fn.centroid[0]), float(fn.centroid[1]))
                    facing_ref = fid
                except (TypeError, ValueError, IndexError, AttributeError):
                    facing_rc = None

        # Bounded neighbour pool: canonical buckets + proximity + related
        # + a KD-tree pull so a frame is projectable even when the caller
        # passed no within_m / related_to.
        raw_ids: list[str] = []
        for _items in relations_out.values():
            raw_ids.extend(it.get("neighbor") for it in _items)
        raw_ids.extend(h.get("neighbor") for h in result.get("proximity", []))
        raw_ids.extend(
            v.get("neighbor_id")
            for v in result.get("related", {}).values()
            if isinstance(v, dict)
        )
        raw_ids.extend(
            hit.get("neighbor_id")
            for hit in edges_source.proximity(feature_id, max_m=_GFC_FRAME_RADIUS_M)
        )
        pool: dict[str, tuple[float, float]] = {}
        for cid in raw_ids:
            if not cid or cid == feature_id or cid == facing_ref or cid in pool:
                continue
            cn = nodes.get(cid)
            if cn is None:
                continue
            try:
                pool[cid] = (float(cn.centroid[0]), float(cn.centroid[1]))
            except (TypeError, ValueError, IndexError, AttributeError):
                continue

        cand_centroid: tuple[float, float] | None = None
        if pool:
            _rs = [p[0] for p in pool.values()]
            _cs = [p[1] for p in pool.values()]
            cand_centroid = (sum(_rs) / len(_rs), sum(_cs) / len(_cs))

        if forced_forward is not None:
            frame_meta: dict[str, Any] = {
                "frame_of_reference": "absolute",
                "frame_basis": f"cardinal:{low}",
                "forward_bearing_deg": round(forced_forward, 1),
                "axis_confidence": 1.0,
            }
            fwd_b: float | None = forced_forward
        else:
            fr = oriented_frame(
                (my_r, my_c),
                facing_rc,
                node.orientation,
                node.orientation_confidence or 0.0,
                cand_centroid,
            )
            frame_meta = {
                "frame_of_reference": fr["frame_of_reference"],
                "frame_basis": fr["frame_basis"],
                "forward_bearing_deg": fr["forward_bearing_deg"],
                "axis_confidence": fr["axis_confidence"],
            }
            fwd_b = fr["forward_bearing_deg"]
        frame_meta["facing_ref"] = facing_ref
        frame_meta["facing_query"] = fkey
        result["frame_meta"] = frame_meta

        if fwd_b is not None and pool:
            fn_list: list[dict[str, Any]] = []
            for cid, crc in pool.items():
                proj = project_in_frame(fwd_b, (my_r, my_c), crc, cell_size_m)
                cn = nodes.get(cid)
                d_m = round(
                    (((crc[0] - my_r) ** 2 + (crc[1] - my_c) ** 2) ** 0.5)
                    * cell_size_m,
                    1,
                )
                fn_list.append(
                    {
                        "neighbor": cid,
                        "name": getattr(cn, "name", None),
                        "category": getattr(cn, "class_name", None),
                        "distance_m": d_m,
                        "forward_m": proj["forward_m"],
                        "left_m": proj["left_m"],
                    }
                )
            fn_list.sort(key=lambda e: e["distance_m"])
            result["frame_neighbors"] = fn_list[:_GFC_FRAME_MAX]

    if node.geo:
        result["geo"] = list(node.geo)
    vf = ctx.view_frame_by_id.get(feature_id)
    if vf is not None:
        result["view_frame"] = {
            "forward_m": round(vf.forward_m, 1),
            "left_m": round(vf.left_m, 1),
            "range_m": round(vf.range_m, 1),
            "bearing_deg": round(vf.bearing_deg, 1),
            "quadrant": vf.quadrant,
        }
    if bucket_truncations:
        result["_truncated"] = {"relations": bucket_truncations}
    return result


def _gfc_canonical_entry(edge: SpatialEdge, neighbor: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "neighbor": edge.target_id,
        "distance_m": edge.centroid_distance_m,
    }
    if neighbor is not None:
        nm = getattr(neighbor, "name", None)
        if nm:
            entry["name"] = nm
    if edge.centroid_direction:
        entry["direction"] = edge.centroid_direction
    if edge.overlap_fraction is not None:
        entry["overlap_fraction"] = edge.overlap_fraction
    return entry


def _gfc_distance_key(entry: dict[str, Any]) -> float:
    d = entry.get("distance_m")
    if d is None:
        return float("inf")
    try:
        return float(d)
    except (TypeError, ValueError):
        return float("inf")


def _gfc_resolve_related_query(
    query: str,
    *,
    nodes: dict[str, Any],
    name_index: dict[str, list[str]],
    self_centroid: tuple[float, float],
    cell_size_m: float,
    radius_m: float,
) -> str | None:
    """Resolve a related_to query to a feature_id. Returns None on miss."""
    qkey = query.strip()
    if not qkey:
        return None
    if qkey in nodes:
        return qkey
    cands = name_index.get(qkey.lower(), [])
    if not cands:
        return None
    my_r, my_c = self_centroid
    in_radius: list[tuple[float, int, str]] = []
    for cfid in cands:
        cn = nodes.get(cfid)
        if cn is None:
            continue
        try:
            cr = float(cn.centroid[0])
            cc = float(cn.centroid[1])
        except (TypeError, ValueError, IndexError, AttributeError):
            continue
        d_m = (((cr - my_r) ** 2 + (cc - my_c) ** 2) ** 0.5) * cell_size_m
        if d_m <= radius_m:
            in_radius.append((d_m, int(getattr(cn, "cell_count", 0) or 0), cfid))
    if not in_radius:
        return None
    in_radius.sort(key=lambda t: (-t[1], t[0]))
    return in_radius[0][2]


def axis_ends_rc(
    points_rc: "Sequence[tuple[float, float]]", orientation_deg: float
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """The two extreme points of ``points_rc`` along a feature's long axis.

    ``orientation_deg`` is the node's orientation, 0 = along rows (N-S),
    90 = along columns (E-W). A road's two ends and a long building's two
    ends come out of its boundary points this way; ``None`` below two
    points.
    """
    pts = [(float(r), float(c)) for r, c in points_rc]
    if len(pts) < 2:
        return None
    theta = math.radians(float(orientation_deg))
    dr, dc = math.cos(theta), math.sin(theta)
    proj = [(r * dr + c * dc, (r, c)) for r, c in pts]
    lo = min(proj, key=lambda t: t[0])[1]
    hi = max(proj, key=lambda t: t[0])[1]
    return lo, hi
