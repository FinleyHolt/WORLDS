"""Runtime updates to the Structured World State: what perception writes into G.

Paper §III-B, "Updates from perception": at each sensing stop the
segmenter's masks are projected into the map frame, so detections enter the
graph in the prior's coordinate frame; repeated detections of the same
object across stops, matched by class and position, are merged into a single
runtime node whose footprint and evidence summary are refined with each
observation; unmatched detections instantiate new nodes; detections are
never merged into prior features. Every upsert below runs those steps:

  match            which runtime node, if any, a detection re-observes
                   (:mod:`worlds.sws.graph.runtime_match`); prior nodes are
                   never candidates.
  merge            a re-observation refines its node: footprint, running
                   confidence, observation count, attribute votes (its
                   colour among them) (:func:`_merge_observation`,
                   :func:`_next_view`).
  insert           an unmatched detection becomes a new ``detected_<N>``
                   node (:func:`_insert_detected_nodes`,
                   :func:`_insert_tracked_node`).
  relation update  the node's footprint relations against its grid
                   neighbourhood, by the bake's rule table
                   (:mod:`worlds.sws.graph.runtime_edges`).

The only tag that separates a runtime node from a prior one is
``MapObject.provenance="detected"`` plus its per-observation counters
(``observation_count``, ``confidence``, ``semantic_attributes`` running
aggregates). The one write perception makes
to a prior node is its percept (:func:`upsert_prior_percept`): the colour
read over its projected footprint, never its geometry.

To avoid recomputing the N^2 bake each upsert, footprints from the bake are
cached on ``ObjectGraph._mask_cache``; each upsert extends or replaces rows
of that cache and scores only those rows against their grid neighbourhood,
so per-upsert cost does not grow with the size of the mapped area.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from worlds.sws.graph.mask_cache import MaskCache, cells_from_source, get_mask_cache
from worlds.sws.graph.model import MapObject, ObjectGraph
from worlds.sws.graph.runtime_edges import emit_edges_for_rows, purge_edges
from worlds.sws.graph.runtime_match import (
    DedupClassBucket,
    find_existing_track,
    match_detection,
)


# ---------------------------------------------------------------------------
# A prior node's percept
# ---------------------------------------------------------------------------


# The colour keys one colour read (``viz/color.py``) produces; they move together.
_BEST_VIEW_COLOR_KEYS = ("color", "color_conf")


def apply_best_view_color(node: MapObject, color_attrs: dict, px: int) -> bool:
    """Replace the node's colour buckets with ``color_attrs`` iff this frame's
    in-view mask pixel count ``px`` strictly exceeds the stored
    ``best_view_px``: the colour is read from the one frame in which the
    object subtended the most pixels, not frozen at first sight and not a
    vote that far, small views dominate. All colour keys move together; a
    key absent from ``color_attrs`` is cleared. Returns True on replace.
    """
    if px <= node.best_view_px:
        return False
    node.best_view_px = px
    for key in _BEST_VIEW_COLOR_KEYS:
        val = color_attrs.get(key)
        val_s = "" if val is None else str(val).strip()
        if val_s:
            node.semantic_attributes[key] = {val_s: 1}
        else:
            node.semantic_attributes.pop(key, None)
    return True


def upsert_prior_percept(graph: ObjectGraph, fid: str, color_attrs: dict, *, px: int) -> bool:
    """Fold a PERCEIVED colour read onto a prebake node from the pixels.

    ``color_attrs`` is the colour read over the prior's projected footprint,
    the same extractor a SAM detection gets, under the best-view rule
    (:func:`apply_best_view_color`). Every sighting bumps
    ``observation_count``, so the prior reads as looked-at
    (``prior_confirmed``). The node's geometry is never touched. A missing
    fid or a non-prebake node is a no-op that returns False.
    """
    node = graph.nodes.get(str(fid))
    if node is None or node.provenance != "prebaked":
        return False
    apply_best_view_color(node, color_attrs, px)
    node.observation_count += 1
    return True


# ---------------------------------------------------------------------------
# Shared by every upsert
# ---------------------------------------------------------------------------


def _mask_cache(graph: ObjectGraph) -> MaskCache:
    """The graph's mask cache, which episode setup attaches to every block
    (``attach_mask_cache``, or the bake's sidecar)."""
    cache = get_mask_cache(graph)
    if cache is None:
        raise RuntimeError("the graph has no mask cache attached (attach_mask_cache)")
    return cache


def _next_detected_id(graph: ObjectGraph) -> str:
    """Return the next ``detected_<idx>`` id for ``graph``.

    A counter cached on the graph, initialised once from the highest
    ``detected_<N>`` id the graph holds and bumped on every issue, so an id
    costs no scan of the node dict.
    """
    counter = graph.__dict__.get("_next_detected_idx")
    if counter is None:
        # Lazy init: scan once to find the highest existing ``detected_<n>``
        # id, then count from there. Subsequent calls skip the scan.
        max_idx = -1
        for nid in graph.nodes:
            if nid.startswith("detected_"):
                try:
                    max_idx = max(max_idx, int(nid[len("detected_") :]))
                except ValueError:
                    continue
        counter = max_idx + 1
    fid = f"detected_{counter}"
    # Defensive against externally-injected ids that might collide.
    while fid in graph.nodes:
        counter += 1
        fid = f"detected_{counter}"
    graph.__dict__["_next_detected_idx"] = counter + 1
    return fid


def _add_to_graph(graph: ObjectGraph, fid: str, node: MapObject) -> None:
    """Enter ``node`` into G under ``fid``."""
    graph.nodes[fid] = node


# ---------------------------------------------------------------------------
# Untracked detections: geolocated, on none of the tile's cells
# ---------------------------------------------------------------------------


#: An untracked detection merges into a same-class detected node whose
#: centroid lies within this radius, or whose footprint it overlaps at
#: this IoU or more.
DEDUP_RADIUS_M = 3.0
IOU_THRESHOLD = 0.3


def upsert_detected(graph: ObjectGraph, node: MapObject) -> str:
    """Insert or merge one detected node; returns the id it resolved to
    (:func:`upsert_detected_batch`)."""
    return upsert_detected_batch(graph, [node])[0]


def upsert_detected_batch(graph: ObjectGraph, nodes: Iterable[MapObject]) -> list[str]:
    """Upsert one frame's worth of geolocated detections that carry no
    tracked footprint: those whose mask covers none of the tile's cells (a
    live frame reaching past the tile's edge). Each still enters the
    Structured World State, at the cell its world position names.

    Matches each node against the current graph (match), folds a match
    into its node (merge) or enters the node as a new one (insert), then
    adds the new nodes' footprints (``node.cells``, else the bbox) to the
    mask cache as one batch and builds their relations (relation update)
    in ``graph.edges``.

    Prebake nodes are never mutated; dedup matches only detected nodes
    of the same class, so repeat observations merge onto their own
    running aggregates.
    """
    nodes_list: list[MapObject] = list(nodes)
    if not nodes_list:
        return []
    # Any path that adds or merges nodes through this function moves
    # centroids, so the cached centroid kd-tree on the graph is stale. Force
    # a rebuild on the next ``graph.proximity()`` query.
    graph.invalidate_proximity_index()
    _stamp_sighting(nodes_list)
    cache = _mask_cache(graph)

    # Every centroid-radius match of this upsert is decided up front: one
    # ``cKDTree.query`` per class against the nodes already present, and one
    # ``query_pairs`` per class for each new node's earliest sibling in the
    # batch, so the per-node loop below is a pair of dict lookups.
    dedup = DedupClassBucket(graph)
    dedup.prepare_static(nodes_list, dedup_radius_m=DEDUP_RADIUS_M)
    within_batch = dedup.prepare_within_batch(nodes_list, dedup_radius_m=DEDUP_RADIUS_M)

    resolved_ids: list[str] = []
    fresh: list[MapObject] = []
    for batch_idx, node in enumerate(nodes_list):
        matched = match_detection(
            dedup,
            node,
            batch_idx=batch_idx,
            within_batch=within_batch,
            resolved_ids=resolved_ids,
            iou_threshold=IOU_THRESHOLD,
            cache=cache,
        )
        if matched is not None:
            _merge_observation(graph.nodes[matched], node)
            resolved_ids.append(matched)
            continue
        fid = _insert_detected_node(graph, node)
        fresh.append(node)
        resolved_ids.append(fid)
        # Later nodes of this batch can re-identify against this one by
        # mask IoU; within-batch centroid dedup is already decided above.
        dedup.add(fid, node)

    if fresh:
        _insert_detected_nodes(graph, cache, fresh)
    return resolved_ids


def _stamp_sighting(nodes: list[MapObject]) -> None:
    """Count each submitted node as observed at least once. Only runtime
    nodes are accepted."""
    for node in nodes:
        if node.provenance != "detected":
            raise ValueError(
                "upsert_detected_batch only accepts provenance='detected' nodes"
            )
        if node.observation_count == 0:
            node.observation_count = 1


def _merge_observation(existing: MapObject, new: MapObject) -> None:
    """Merge: fold a repeat observation of the same object into its node.

    Confidence is a running average so a single weak frame cannot collapse
    a well-supported detection, and a lucky strong frame cannot elevate a
    flake. ``observation_count`` counts merged frames so consumers can
    weigh ``confidence x observation_count`` as the true support strength.
    """
    existing.observation_count += 1
    n = existing.observation_count
    existing.confidence = (
        (existing.confidence * (n - 1) + new.confidence) / n
        if n > 0
        else new.confidence
    )
    _add_attribute_votes(existing, new)


def _add_attribute_votes(existing: MapObject, new: MapObject) -> None:
    """Add the new view's attribute reads to the node's ``{value: count}``
    votes, its colour mix among them, which ``colour_reading`` averages over
    the views."""
    for key, observed in new.semantic_attributes.items():
        bucket = existing.semantic_attributes.setdefault(key, {})
        if isinstance(observed, dict):
            for value, count in observed.items():
                bucket[value] = bucket.get(value, 0) + int(count)
        else:
            value = str(observed)
            bucket[value] = bucket.get(value, 0) + 1


def _insert_detected_node(graph: ObjectGraph, node: MapObject) -> str:
    """Insert: enter an unmatched detection into G as a new runtime node,
    ``detected_<N>``. Its footprint and relations follow, for the whole
    batch at once (:func:`_insert_detected_nodes`)."""
    fid = _next_detected_id(graph)
    node.id = fid
    _add_to_graph(graph, fid, node)
    return fid


def _insert_detected_nodes(graph: ObjectGraph, cache: MaskCache, fresh: list[MapObject]) -> None:
    """The batch's new nodes into the mask cache, then their relations.

    Footprints are cell lists, ``node.cells`` else the bbox, by the rule the
    rasterising version used (the ``(K, H, W)`` bool buffer it built cost
    ~800 MB of zero-init for one 'vegetation' concept at city scale). The
    rows go into the cache in one vectorised block (capacity grows once),
    and since they are then in the cache's cell index, the relation update
    queries each one's grid neighbourhood rather than scoring it against
    every existing row. A merge into a new node later in its batch moves
    none of what its row is built from (footprint, centroid, cell count).
    """
    shape = cache.grid_shape
    cells = [cells_from_source(node.cells, node.bbox, shape) for node in fresh]
    # The first index the batch will occupy.
    n0 = cache._n
    cache.add_batch(
        [node.id for node in fresh],
        cells,
        np.asarray([(float(n.centroid[0]), float(n.centroid[1])) for n in fresh], dtype=np.float32),
        np.asarray([int(n.cell_count) for n in fresh], dtype=np.int64),
    )
    emit_edges_for_rows(graph, cache, np.arange(n0, n0 + len(fresh)))
    # Seed empty edge lists for any newly inserted nodes that did not
    # pick up any neighbours; keeps ``graph.edges[fid]`` defined.
    for node in fresh:
        graph.edges.setdefault(node.id, [])


# ---------------------------------------------------------------------------
# Tracked detections: a full ground mask per track, re-identified across frames
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Footprint:
    """One frame's 2 m footprint of a detection: its flat cell ids (in the
    cache's row-major order), cell count, centroid cell and bbox."""

    cells: np.ndarray
    cell_count: int
    centroid: tuple[int, int]
    bbox: tuple[int, int, int, int]


def _footprint(grid_mask: np.ndarray, cache: MaskCache) -> _Footprint | None:
    """The detection's footprint off its projected ``grid_mask``; ``None``
    when the mask is empty. ``np.where`` already yields the cells in the
    cache's row-major flat-id order, so they are reused as they come."""
    hm_rows, hm_cols = np.where(np.asarray(grid_mask, dtype=bool))
    if hm_rows.size == 0:
        return None
    return _Footprint(
        cells=(hm_rows * cache.W + hm_cols).astype(np.int32),
        cell_count=int(hm_rows.size),
        centroid=(int(round(float(hm_rows.mean()))), int(round(float(hm_cols.mean())))),
        bbox=(
            int(hm_rows.min()),
            int(hm_cols.min()),
            int(hm_rows.max()),
            int(hm_cols.max()),
        ),
    )


def _voxel_union(prior: np.ndarray | None, voxel_sets: list[np.ndarray]) -> np.ndarray:
    """The node's voxels with this frame's added: the union of ``prior`` and
    every one of ``voxel_sets``, as unique ``(z, row, col)`` rows."""
    parts = [np.asarray(v, dtype=np.int32).reshape(-1, 3) for v in voxel_sets]
    if prior is not None:
        parts.insert(0, prior)
    return np.unique(np.concatenate(parts, axis=0), axis=0)


@dataclass(frozen=True)
class _View:
    """One frame's sightings of one node, taken as one view of it: the
    union of their masks (``mask``, its ``footprint``) and their voxel sets,
    their highest confidence, and the sighting with the largest mask
    (``lead``), whose track id and attribute reads the node takes."""

    lead: dict
    mask: np.ndarray
    footprint: _Footprint | None
    voxel_sets: list[np.ndarray]
    confidence: float


def _view(sightings: list[dict], cache: MaskCache) -> _View:
    """The one view ``sightings`` (one frame's, of one node) make."""
    mask = np.logical_or.reduce([r["grid_mask"] for r in sightings])
    return _View(
        lead=max(sightings, key=lambda r: int(np.count_nonzero(r["grid_mask"]))),
        mask=mask,
        footprint=_footprint(mask, cache),
        voxel_sets=[r["voxel_set"] for r in sightings],
        confidence=max(float(r["confidence"]) for r in sightings),
    )


def _set_geometry(node: MapObject, view: _View, voxels: np.ndarray) -> None:
    """The node takes the view's footprint, its cells and its lead's track
    id (a node the voxel matcher found under a new track id takes that id,
    so the next frame's exact-id match lands on it), and ``voxels``."""
    footprint = view.footprint
    node.track_id = view.lead["track_id"]
    node.cells = np.argwhere(view.mask).astype(np.int32)
    node.centroid = footprint.centroid
    node.bbox = footprint.bbox
    node.cell_count = footprint.cell_count
    node.voxels = voxels


def _first_view(node: MapObject, view: _View) -> None:
    """A node's first view sets it: geometry, confidence, one observation
    and the lead's attribute reads."""
    _set_geometry(node, view, _voxel_union(None, view.voxel_sets))
    node.confidence = view.confidence
    node.observation_count = 1
    node.semantic_attributes = {
        key: dict(votes) for key, votes in view.lead["base_node"].semantic_attributes.items()
    }


def _insert_tracked_node(graph: ObjectGraph, cache: MaskCache, view: _View) -> str:
    """Insert: a track no runtime node holds becomes a new ``detected_<N>``
    node, its lead's ``base_node`` set from the view, its row added to the
    mask cache and its relations built against the rest of the graph.
    Returns the new id."""
    fid = _next_detected_id(graph)
    node = view.lead["base_node"]
    node.id = fid
    _first_view(node, view)
    _add_to_graph(graph, fid, node)
    footprint = view.footprint
    cache.add(
        fid,
        footprint.cells,
        centroid=(float(footprint.centroid[0]), float(footprint.centroid[1])),
        cell_count=footprint.cell_count,
    )
    emit_edges_for_rows(graph, cache, np.array([cache._fid_to_idx[fid]]))
    graph.edges.setdefault(fid, [])
    return fid


def _next_view(node: MapObject, view: _View) -> None:
    """Merge: a re-observed track refines its node. The footprint is the
    latest view's, the confidence a running mean over the views, the lead's
    attribute reads (its colour among them) join the node's votes, and the
    view's voxels join the node's."""
    _set_geometry(node, view, _voxel_union(node.voxels, view.voxel_sets))
    node.observation_count += 1
    n_obs = node.observation_count
    node.confidence = (node.confidence * (n_obs - 1) + view.confidence) / n_obs
    _add_attribute_votes(node, view.lead["base_node"])


def _replace_cache_row(cache: MaskCache, fid: str, footprint: _Footprint) -> None:
    """The node's mask-cache row takes the latest footprint, in place (the
    row index, which the packed edge columns point at, is kept)."""
    cache.replace(
        fid,
        footprint.cells,
        centroid=(float(footprint.centroid[0]), float(footprint.centroid[1])),
        cell_count=footprint.cell_count,
    )


def _check_replace(r: dict, cache: MaskCache) -> None:
    """Refuse a replace record the upsert cannot fold."""
    if r["base_node"].provenance != "detected":
        raise ValueError("upsert_tracked_detected_batch only accepts provenance='detected' nodes")
    if r["grid_mask"].shape != cache.grid_shape:
        raise ValueError(f"grid_mask shape {r['grid_mask'].shape} != cache grid {cache.grid_shape}")


def upsert_tracked_detected_batch(graph: ObjectGraph, replaces: list[dict]) -> list[str]:
    """Upsert one frame's tracked detections, each with its ground mask on
    the tile grid and its voxels.

    ``replaces`` holds one record per detection: ``track_id``, ``base_node``
    (class, tags, label and attribute reads), ``grid_mask``, ``confidence``,
    ``voxel_set`` and ``voxel_z_range``. The steps:

    1. match every record against the graph as it stood
       (:func:`~worlds.sws.graph.runtime_match.find_existing_track`: the
       track id, then 3D voxel coverage within the class);
    2. insert the first sightings in order. A first sighting that matches
       a node an earlier one of this frame started is a fragment of it,
       and that node is set again from all its fragments;
    3. merge each re-observed node once, from all the frame's records that
       matched it, and replace its mask-cache row in place;
    4. one relation update over the re-observed rows: one purge, one
       ``sparse_edges_for_rows`` call, which emits each pair once.

    Every record that lands on one node (a frame can split one object into
    several masks) makes one view of it (:class:`_View`): one observation,
    the union of their masks as its footprint and of their voxels, the
    highest confidence, the largest mask's attribute reads. Each node's
    relations end computed from the frame's final footprints, each pair
    once: a footprint that changes after a relation was built purges and
    re-emits that node's relations.

    Returns, in input order, the node each record landed on.
    """
    if not replaces:
        return []
    cache = _mask_cache(graph)
    for r in replaces:
        _check_replace(r, cache)
    # Every path below moves or adds a centroid, so the cached centroid
    # kd-tree is stale.
    graph.invalidate_proximity_index()

    # Matched before anything of this frame lands: the inserts below change
    # the graph, so a later lookup is not guaranteed to reproduce this split.
    landed: list[str | None] = [find_existing_track(graph, r) for r in replaces]
    seen: dict[str, list[dict]] = {}
    for r, fid in zip(replaces, landed):
        if fid is not None:
            seen.setdefault(fid, []).append(r)
    re_observed = list(seen)

    # A first sighting can only match a node an earlier first sighting of
    # this frame started: the nodes present before the frame are unchanged
    # until step 3.
    for i, r in enumerate(replaces):
        if landed[i] is not None:
            continue
        fid = find_existing_track(graph, r)
        if fid is None:
            view = _view([r], cache)
            if view.footprint is None:
                # An empty projection; nothing to upsert.
                landed[i] = ""
                continue
            fid = _insert_tracked_node(graph, cache, view)
            seen[fid] = [r]
        else:
            seen[fid].append(r)
            view = _view(seen[fid], cache)
            _first_view(graph.nodes[fid], view)
            _replace_cache_row(cache, fid, view.footprint)
            purge_edges(graph, [fid])
            emit_edges_for_rows(graph, cache, np.array([cache._fid_to_idx[fid]]))
        landed[i] = fid

    replaced: list[str] = []
    for fid in re_observed:
        view = _view(seen[fid], cache)
        node = graph.nodes[fid]
        if view.footprint is None:
            # An empty projection re-observes its node and changes nothing
            # but the track id.
            node.track_id = view.lead["track_id"]
            continue
        _next_view(node, view)
        _replace_cache_row(cache, fid, view.footprint)
        replaced.append(fid)
    purge_edges(graph, replaced)
    if replaced:
        emit_edges_for_rows(graph, cache, np.array([cache._fid_to_idx[f] for f in replaced], dtype=np.int32))
    return landed
