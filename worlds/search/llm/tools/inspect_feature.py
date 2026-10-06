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
  long axis, the two directions across it and its two ends;
- neighbours, each on request: those within a radius (``within_m``), named
  ones (``related_to``), those across the long axis on each side, and every nearby object
  placed in a frame of reference (``frame_facing``);
- observation context: where the object stands from the drone, on the
  compass every reader reports (north-up, whichever way the drone faces).
"""

from __future__ import annotations

import logging
import math
from typing import Any, Sequence

from worlds.search.llm.tools.context import ToolContext
from worlds.sws.graph.mask_cache import get_mask_cache
from worlds.sws.graph.model import ObjectGraph, SpatialEdge
from worlds.sws.graph.provenance import classify_node
from worlds.sws.spatial import (
    CARDINAL_BEARING_DEG,
    cell_centre_xy,
    DIRECTION_GROUPS,
    compass_bearing_deg,
    compass_direction,
    oriented_frame,
    project_in_frame,
)

_log = logging.getLogger(__name__)


_CANONICAL_RELATIONS: tuple[str, ...] = ("contains", "overlaps", "adjacent")

#: The orientation confidence at which an object's own axis frames its
#: scene (``spatial.oriented_frame``).
_MIN_AXIS_CONF = 0.35
_GFC_BUCKET_CAP = 50
_GFC_RELATED_TO_RADIUS_DEFAULT_M = 200.0
_GFC_RELATED_TO_RADIUS_CAP_M = 500.0
_GFC_WITHIN_TOP_K_DEFAULT = 20
_GFC_ACROSS_RADIUS_M = 100.0
_GFC_ACROSS_PER_SIDE_CAP = 25
# Frame-fold neighbour pull: bounded so the projected list cannot blow
# the tool size cap on its own.
_GFC_FRAME_RADIUS_M = 150.0
_GFC_FRAME_MAX = 40
# The orientation confidence an object is oriented at: below it, it has no
# long axis and no intrinsic frame (passed as ``oriented_frame``'s
# ``min_axis_conf``). The served tool descriptions state it from here.
_MIN_AXIS_CONF = 0.35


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
    include_across_neighbors: bool | None = None,
    frame_facing: str | None = None,
) -> dict[str, Any]:
    """Get a feature's metadata and spatial relations.

    Default returns only canonical relations (contains / overlaps / adjacent).
    Proximity edges are opt-in via ``within_m`` and capped by ``within_top_k``.
    Targeted neighbour lookup is via ``related_to`` (id or name). Bucketing
    the neighbours across the long axis is opt-in via
    ``include_across_neighbors``.
    """
    graph = ctx.graph
    node = graph.nodes.get(feature_id)
    if node is None:
        return {"error": f"Feature '{feature_id}' not found"}
    relations, truncations, edge_to_target = _relations(graph, feature_id, include_relations)

    # No natural-language description is surfaced: per the CityNav protocol
    # (Lee et al. 2024/2025) the agent receives one description per episode
    # (the operator instruction), and a node carries none.
    result = _identity(ctx, node)
    result["relations"] = relations
    extent = _mask_extent(graph, node)
    if extent is not None:
        result["cells_extent_m"] = extent
    axis = _long_axis(ctx, node)
    result.update(axis)

    cell_size_m = float(ctx.cell_size_m)
    try:
        self_rc = (float(node.centroid[0]), float(node.centroid[1]))
    except (TypeError, ValueError, IndexError, AttributeError):
        self_rc = (0.0, 0.0)
    if within_m is not None:
        result["proximity"] = _within(graph, feature_id, within_m, within_top_k, within_categories)
    if related_to:
        result["related"] = _related(
            graph.nodes, edge_to_target, related_to, related_to_radius_m, self_rc, cell_size_m
        )
    across_dirs = axis.get("across_directions")
    if include_across_neighbors and across_dirs:
        result["across_neighbors"] = _across_neighbours(graph, feature_id, relations, *across_dirs)
    if frame_facing is not None:
        frame_meta, frame_neighbours = _frame_fold(
            graph, node, feature_id, frame_facing, relations,
            result.get("proximity", []), result.get("related", {}), self_rc, cell_size_m,
        )
        result["frame_meta"] = frame_meta
        if frame_neighbours is not None:
            result["frame_neighbors"] = frame_neighbours

    from_drone = _from_drone(ctx, result["world_xy"])
    if from_drone is not None:
        result["from_drone"] = from_drone
    if truncations:
        result["_truncated"] = {"relations": truncations}
    return result


def _relations(
    graph: ObjectGraph, feature_id: str, include_relations: list[str] | None
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, Any]], dict[str, SpatialEdge]]:
    """The object's canonical relations, bucketed and capped.

    Returns ``(relations, truncations, edge_to_target)``: the buckets
    ``include_relations`` asks for (all three when it names none), each
    nearest first and cut at ``_GFC_BUCKET_CAP``; a note per cut bucket; and
    the object's edge to each neighbour, which ``related_to`` reads.
    """
    if include_relations is None:
        include_set = set(_CANONICAL_RELATIONS)
    else:
        include_set = {r for r in include_relations if r in _CANONICAL_RELATIONS}
        if not include_set:
            include_set = set(_CANONICAL_RELATIONS)

    nodes = graph.nodes
    buckets: dict[str, list[dict[str, Any]]] = {r: [] for r in _CANONICAL_RELATIONS}
    edge_to_target: dict[str, SpatialEdge] = {}
    # The bake / runtime emit only canonical-relation edges.
    # Centroid-distance proximity flows through ``graph.proximity()``
    # (the within_m and across sections). Any leftover
    # ``relation is None`` entry on an in-flight graph is silently ignored
    # here so the canonical bucketing stays clean.
    for edge in graph.edges.get(feature_id, []):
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
    return relations_out, bucket_truncations, edge_to_target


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


def _identity(ctx: ToolContext, node: Any) -> dict[str, Any]:
    """The object itself: id, name, class, tags, where it came from
    (``source_tier``) and its provenance state, its grid centroid and world
    position, size and orientation."""
    tags = node.tags or {}
    source_tier = tags.get("source_tier")
    if source_tier is None:
        source_tier = (
            "osm_prebake"
            if getattr(node, "provenance", "prebaked") == "prebaked"
            else "runtime_detection"
        )
    return {
        "id": node.id,
        "name": node.name,
        "category": node.class_name,
        "tags": tags,
        "source_tier": source_tier,
        "provenance_state": classify_node(node, ctx._prebake_confirmed),
        # Grid-cell centroid is retained in the payload; the reasoner
        # uses ``world_xy`` when placing tour-plan poses.
        "centroid": list(node.centroid),
        "world_xy": _world_xy(ctx, node),
        "cell_count": node.cell_count,
        "orientation": node.orientation,
        "orientation_confidence": node.orientation_confidence,
    }


def _from_drone(ctx: ToolContext, world_xy: list[float] | None) -> dict[str, Any] | None:
    """Where the object stands from the drone: its distance, compass
    bearing and direction, north-up whichever way the drone faces; ``None``
    with no drone pose."""
    pose = ctx.robot_pose
    if pose is None or world_xy is None:
        return None
    d_east = float(world_xy[0]) - float(pose.x)
    d_north = float(world_xy[1]) - float(pose.y)
    bearing = compass_bearing_deg(d_north, d_east)
    return {
        "distance_m": round(math.hypot(d_east, d_north), 1),
        "bearing_deg": round(bearing, 1),
        "direction": compass_direction(bearing),
    }


def _world_xy(ctx: ToolContext, node: Any) -> list[float] | None:
    """The object's grid centroid as world ``(x_m, y_m)``.

    The reasoner's tour-plan poses target the feature in the frame they will
    fly in. Without ``world_xy`` the reasoner writes grid integers into the
    pose field thinking they are world metres (e.g. grid centroid (124, 89)
    ends up as pose=(x=124, y=89) when the world coordinate is
    (388.7, 262.6)).
    """
    cell = float(ctx.cell_size_m) if ctx.cell_size_m else 0.0
    if cell <= 0:
        return None
    try:
        row, col = float(node.centroid[0]), float(node.centroid[1])
    except (TypeError, ValueError, IndexError):
        return None
    x, y = cell_centre_xy(row, col, ctx.tile_origin_xy, cell)
    return [round(float(x), 2), round(float(y), 2)]


def _mask_extent(graph: ObjectGraph, node: Any) -> list[float] | None:
    """Long × short extent in metres, derived from the cached mask.

    An AABB (``bbox``) is deliberately not exposed: it is a Goodhart for
    thin diagonals, where a building's tight bbox swallows unrelated
    detections via edge-distance measures. ``cells_extent_m`` reports the
    principal-axis extents of the actual mask, which the reasoner uses for
    size-aware reasoning without AABB semantics.
    """
    cache = get_mask_cache(graph) if graph is not None else None
    if cache is None or node.id not in cache:
        return None
    extent = cache.long_short_extent_m(node.id)
    return [
        round(float(extent[0]), 1),
        round(float(extent[1]), 1),
    ]


def _long_axis(ctx: ToolContext, node: Any) -> dict[str, Any]:
    """An oriented object's long axis: its bearing and direction, the two
    bearings and directions across it (perpendicular to the axis, the way
    its long sides face: north and south of an east-west road), and the
    two ends of the axis in world metres. Empty for an object that is not
    oriented, its orientation confidence below ``_MIN_AXIS_CONF``.

    Long-axis derivations are cheap and small (4 scalars + 2 strings); they
    are always emitted for an oriented node, so the reasoner can name a side
    of it without deriving bearings.
    """
    if node.orientation is None or float(node.orientation_confidence or 0.0) < _MIN_AXIS_CONF:
        return {}
    cell = float(ctx.cell_size_m) if ctx.cell_size_m else 0.0
    long_bearing = float(node.orientation) % 180.0
    across_a = (long_bearing + 90.0) % 360.0
    across_b = (across_a + 180.0) % 360.0
    out: dict[str, Any] = {
        "long_axis_bearing": round(long_bearing, 1),
        "across_bearings": [round(across_a, 1), round(across_b, 1)],
        "long_axis_direction": compass_direction(long_bearing),
        "across_directions": [compass_direction(across_a), compass_direction(across_b)],
    }
    # The two ends of a long feature, in world metres (a road's terminus
    # and its far end, a long building's two ends), read off its box.
    pts_rc: list[tuple[float, float]] = []
    if node.bbox is not None:
        r0, c0, r1, c1 = node.bbox
        pts_rc = [(r0, c0), (r0, c1), (r1, c0), (r1, c1)]
    ends = axis_ends_rc(pts_rc, long_bearing) if cell > 0 else None
    if ends is not None:
        out["ends_xy"] = [
            [round(float(v), 1) for v in cell_centre_xy(r, c, ctx.tile_origin_xy, cell)]
            for r, c in ends
        ]
    return out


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


def _within(
    graph: ObjectGraph,
    feature_id: str,
    within_m: Any,
    within_top_k: Any,
    within_categories: list[str] | None,
) -> list[dict[str, Any]]:
    """The neighbours whose centroids lie within ``within_m``, nearest first,
    at most ``within_top_k`` of them, optionally of ``within_categories``.

    Proximity comes from the graph's lazy KD-tree query, not from
    relation=null edges, which the bake does not emit.
    """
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
    prox_hits = (
        graph.proximity(
            feature_id,
            max_m=within_m_f,
            top_k=(top_k_i if top_k_i > 0 else None),
            categories=within_categories,
        )
        if top_k_i > 0
        else []
    )
    return [_as_neighbour(h) for h in prox_hits]


def _as_neighbour(hit: dict[str, Any]) -> dict[str, Any]:
    """A proximity hit keyed the way the model reads a neighbour:
    ``neighbor`` for ``neighbor_id``, every other key as it is."""
    return {
        "neighbor": hit["neighbor_id"],
        **{k: v for k, v in hit.items() if k != "neighbor_id"},
    }


def _related(
    nodes: dict[str, Any],
    edge_to_target: dict[str, SpatialEdge],
    related_to: list[str],
    related_to_radius_m: Any,
    self_rc: tuple[float, float],
    cell_size_m: float,
) -> dict[str, dict[str, Any]]:
    """This object's relation to each object ``related_to`` names, keyed by
    the caller's own words: an id, or else a name looked up within
    ``related_to_radius_m`` (default 200 m, cap 500 m)."""
    try:
        radius_f = (
            float(related_to_radius_m)
            if related_to_radius_m is not None
            else _GFC_RELATED_TO_RADIUS_DEFAULT_M
        )
    except (TypeError, ValueError):
        radius_f = _GFC_RELATED_TO_RADIUS_DEFAULT_M
    radius_f = min(_GFC_RELATED_TO_RADIUS_CAP_M, max(0.0, radius_f))
    name_index = _name_index(nodes)
    related_out: dict[str, dict[str, Any]] = {}
    for q in related_to:
        if not isinstance(q, str):
            continue
        target_fid = _gfc_resolve_related_query(
            q,
            nodes=nodes,
            name_index=name_index,
            self_centroid=self_rc,
            cell_size_m=cell_size_m,
            radius_m=radius_f,
        )
        if target_fid is None:
            related_out[q] = {"error": "not found"}
            continue
        related_out[q] = _related_entry(
            target_fid, nodes.get(target_fid), edge_to_target.get(target_fid), self_rc, cell_size_m
        )
    return related_out


def _related_entry(
    target_fid: str,
    tnode: Any,
    edge: SpatialEdge | None,
    self_rc: tuple[float, float],
    cell_size_m: float,
) -> dict[str, Any]:
    """One ``related`` row: the edge's relation, distance and direction when
    the graph holds one, else ``relation: null`` with the centroid distance
    and direction computed here."""
    my_r, my_c = self_rc
    entry: dict[str, Any] = {"neighbor": target_fid}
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
        # No edge: the centroids' distance and direction, on the compass
        # the edges use.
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
        entry["direction"] = compass_direction(compass_bearing_deg(dr, dc))
    return entry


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


def _name_index(nodes: dict[str, Any]) -> dict[str, list[str]]:
    """Every named object's id under its lower-cased name, for the name
    lookups of ``related_to`` and ``frame_facing``."""
    name_index: dict[str, list[str]] = {}
    for nid, n in nodes.items():
        nm = getattr(n, "name", None)
        if nm:
            name_index.setdefault(str(nm).strip().lower(), []).append(nid)
    return name_index


def _across_neighbours(
    graph: ObjectGraph,
    feature_id: str,
    relations: dict[str, list[dict[str, Any]]],
    across_a_dir: str,
    across_b_dir: str,
) -> dict[str, list[dict[str, Any]]]:
    """The neighbours across an oriented object's long axis, on each side,
    keyed by that side's direction, nearest first and capped per side.

    Pulls from the canonical buckets first, then proximity hits within
    ``_GFC_ACROSS_RADIUS_M`` from the graph's lazy KD-tree (relation=null
    edges are not stored); a neighbour in both is listed once, as its
    relation lists it. Proximity neighbours reach here only when the
    caller opted in to the across neighbours; they are NOT exposed by
    default.
    """
    side_neighbours: dict[str, list[dict[str, Any]]] = {
        across_a_dir: [],
        across_b_dir: [],
    }
    candidate_pool: dict[str, dict[str, Any]] = {}
    for items in relations.values():
        for rel in items:
            candidate_pool.setdefault(rel["neighbor"], rel)
    for hit in graph.proximity(feature_id, max_m=_GFC_ACROSS_RADIUS_M):
        if not hit.get("direction"):
            continue
        candidate_pool.setdefault(hit["neighbor_id"], _as_neighbour(hit))
    for rel in candidate_pool.values():
        rd = rel.get("direction")
        if not rd:
            continue
        if rd in DIRECTION_GROUPS.get(across_a_dir, frozenset()):
            side_neighbours[across_a_dir].append(rel)
        elif rd in DIRECTION_GROUPS.get(across_b_dir, frozenset()):
            side_neighbours[across_b_dir].append(rel)
    for k, v in list(side_neighbours.items()):
        v.sort(key=_gfc_distance_key)
        side_neighbours[k] = v[:_GFC_ACROSS_PER_SIDE_CAP]
    return side_neighbours


def _frame_fold(
    graph: ObjectGraph,
    node: Any,
    feature_id: str,
    frame_facing: str,
    relations: dict[str, list[dict[str, Any]]],
    proximity: list[dict[str, Any]],
    related: dict[str, dict[str, Any]],
    self_rc: tuple[float, float],
    cell_size_m: float,
) -> tuple[dict[str, Any], list[dict[str, Any]] | None]:
    """The scene folded into this object's frame of reference.

    ``frame_facing`` names what "forward" points at: a cardinal word (an
    absolute frame), or an object by id or name. With no resolvable facing
    the object's own axis is used when it is oriented (``oriented_frame``),
    else the frame is underdetermined. Returns ``(frame_meta,
    frame_neighbors)``: the resolved frame, and each nearby object's signed
    ``forward_m`` / ``left_m`` in it, nearest first (``None`` when the
    frame has no forward bearing or nothing is nearby).
    """
    nodes = graph.nodes
    fkey = str(frame_facing).strip()
    low = fkey.lower()
    facing_rc, facing_ref, forced_forward = _resolve_facing(nodes, fkey, self_rc, cell_size_m)
    pool = _frame_pool(graph, feature_id, facing_ref, relations, proximity, related)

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
            self_rc,
            facing_rc,
            node.orientation,
            node.orientation_confidence or 0.0,
            cand_centroid,
            min_axis_conf=_MIN_AXIS_CONF,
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

    if fwd_b is None or not pool:
        return frame_meta, None
    my_r, my_c = self_rc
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
    return frame_meta, fn_list[:_GFC_FRAME_MAX]


def _resolve_facing(
    nodes: dict[str, Any], fkey: str, self_rc: tuple[float, float], cell_size_m: float
) -> tuple[tuple[float, float] | None, str | None, float | None]:
    """What ``frame_facing`` names: ``(facing_rc, facing_ref,
    forced_forward)``. A cardinal word fixes the forward bearing; an id, or a
    name within ``_GFC_RELATED_TO_RADIUS_CAP_M``, gives the centroid forward
    points at; anything else resolves to nothing."""
    low = fkey.lower()
    if low in CARDINAL_BEARING_DEG:
        return None, low, CARDINAL_BEARING_DEG[low]
    if not fkey:
        return None, None, None
    fid: str | None = fkey if fkey in nodes else None
    if fid is None:
        fid = _gfc_resolve_related_query(
            fkey,
            nodes=nodes,
            name_index=_name_index(nodes),
            self_centroid=self_rc,
            cell_size_m=cell_size_m,
            radius_m=_GFC_RELATED_TO_RADIUS_CAP_M,
        )
    if fid is None:
        return None, None, None
    fn = nodes.get(fid)
    try:
        return (float(fn.centroid[0]), float(fn.centroid[1])), fid, None
    except (TypeError, ValueError, IndexError, AttributeError):
        return None, None, None


def _frame_pool(
    graph: ObjectGraph,
    feature_id: str,
    facing_ref: str | None,
    relations: dict[str, list[dict[str, Any]]],
    proximity: list[dict[str, Any]],
    related: dict[str, dict[str, Any]],
) -> dict[str, tuple[float, float]]:
    """The neighbours a frame places, by centroid: the canonical buckets,
    the proximity and related rows, and a KD-tree pull within
    ``_GFC_FRAME_RADIUS_M``, so a frame is projectable even when the caller
    passed no within_m / related_to. Bounded, so the projected list cannot
    blow the tool size cap on its own."""
    nodes = graph.nodes
    raw_ids: list[str] = []
    for _items in relations.values():
        raw_ids.extend(it.get("neighbor") for it in _items)
    raw_ids.extend(h.get("neighbor") for h in proximity)
    raw_ids.extend(
        v.get("neighbor")
        for v in related.values()
        if isinstance(v, dict)
    )
    raw_ids.extend(
        hit.get("neighbor_id")
        for hit in graph.proximity(feature_id, max_m=_GFC_FRAME_RADIUS_M)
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
    return pool
