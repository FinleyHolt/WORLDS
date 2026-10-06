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
                   colour among them), evidence references
                   (:func:`_merge_observation`, :func:`_refresh_tracked_node`).
  insert           an unmatched detection becomes a new ``detected_<N>``
                   node (:func:`_insert_detected_nodes`,
                   :func:`_insert_tracked_node`).
  relation update  the node's footprint relations against its grid
                   neighbourhood, by the bake's rule table
                   (:mod:`worlds.sws.graph.runtime_edges`).

The only tag that separates a runtime node from a prior one is
``MapObject.provenance="detected"`` plus its per-observation counters
(``first_seen_t``, ``last_seen_t``, ``observation_count``, ``confidence``,
``semantic_attributes`` running aggregates). The one write perception makes
to a prior node is its percept (:func:`upsert_prior_percept`): the colour
read over its projected footprint, never its geometry.

To avoid recomputing the N^2 bake each upsert, footprints from the bake are
cached on ``ObjectGraph._mask_cache``; each upsert extends or replaces rows
of that cache and scores only those rows against their grid neighbourhood,
so per-upsert cost does not grow with the size of the mapped area.
"""

from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass
from typing import Iterable

import numpy as np

from worlds.sws.graph.mask_belief import MaskBelief, update_mask_belief
from worlds.sws.graph.mask_cache import MaskCache, attach_mask_cache, cells_from_source, get_mask_cache, infer_grid_shape
from worlds.sws.graph.model import MapObject, ObjectGraph
from worlds.sws.graph.runtime_edges import emit_edges_for_rows, purge_edges
from worlds.sws.graph.runtime_match import (
    DedupClassBucket,
    _find_track,
    _find_track_3d,
    find_existing_track,
    has_voxels,
    match_detection,
)


# ---------------------------------------------------------------------------
# A prior node's percept
# ---------------------------------------------------------------------------


# The colour keys one M6 read produces; they move together.
_BEST_VIEW_COLOR_KEYS = ("color", "color_conf", "color_shade", "color_flag")


def apply_best_view_color(node: MapObject, color_attrs: dict, px: int) -> bool:
    """Replace the node's colour buckets with ``color_attrs`` iff this frame's
    in-view mask pixel count ``px`` strictly exceeds the stored
    ``best_view_px``: the colour is read from the one frame in which the
    object subtended the most pixels, not frozen at first sight and not a
    vote that far, small views dominate. All colour keys move together; a
    key absent from ``color_attrs`` is cleared. Returns True on replace.
    """
    try:
        px = int(px or 0)
    except (TypeError, ValueError):
        px = 0
    if px <= 0 or px <= int(getattr(node, "best_view_px", 0) or 0):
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


def upsert_prior_percept(
    graph: ObjectGraph,
    fid: str,
    attrs: dict,
    *,
    px: int = 0,
    now: float | None = None,
) -> bool:
    """Merge a PERCEIVED attribute set onto a prebake node from the pixels.

    ``attrs`` is the M6 colour read over the prior's projected footprint,
    the same extractor a SAM detection gets. Colour keys obey the
    best-view rule (:func:`apply_best_view_color`); other keys accumulate
    as ``{value: count}``. Every non-empty sighting bumps
    ``observation_count`` and the seen clocks, so the prior reads as
    looked-at (``prior_confirmed``). The node's geometry is never
    touched. A missing fid, a non-prebake node, or empty ``attrs`` is a
    no-op that returns False.
    """
    nodes = getattr(graph, "nodes", None)
    if not isinstance(nodes, dict) or not attrs:
        return False
    node = nodes.get(str(fid))
    if node is None or getattr(node, "provenance", None) != "prebaked":
        return False
    color_attrs = {k: attrs[k] for k in _BEST_VIEW_COLOR_KEYS if k in attrs}
    other_attrs = {k: v for k, v in attrs.items() if k not in _BEST_VIEW_COLOR_KEYS}
    touched = apply_best_view_color(node, color_attrs, px)
    if color_attrs and any(str(v).strip() for v in color_attrs.values()):
        touched = True
    for key, value in other_attrs.items():
        key_s = str(key).strip()
        val_s = str(value).strip()
        if not key_s or not val_s:
            continue
        bucket = node.semantic_attributes.setdefault(key_s, {})
        bucket[val_s] = bucket.get(val_s, 0) + 1
        touched = True
    if not touched:
        return False
    now = now if now is not None else time.time()
    if node.first_seen_t is None:
        node.first_seen_t = now
    node.last_seen_t = now
    node.observation_count += 1
    return True


# ---------------------------------------------------------------------------
# Shared by every upsert
# ---------------------------------------------------------------------------


def _ensure_mask_cache(
    graph: ObjectGraph, *, grid_shape: tuple[int, int] | None
) -> MaskCache:
    """Return the graph's mask cache, building one lazily if missing.

    The runner and bake should call ``attach_mask_cache`` with the exact
    ``grid_shape`` and ``features`` dict. Tests and tools without those
    in hand fall through to a bbox-inferred cache: correct for point
    detections and good enough for approximate overlap against prebake
    bboxes.
    """
    cache = get_mask_cache(graph)
    if cache is not None:
        return cache
    shape = grid_shape if grid_shape is not None else infer_grid_shape(graph)
    return attach_mask_cache(graph, shape)


def _next_detected_id(graph: ObjectGraph) -> str:
    """Return the next ``detected_<idx>`` id for ``graph``.

    Uses a monotonic counter cached on the graph instead of rescanning
    the full node dict every call. The old O(N) scan was the dominant
    Python cost in city-scale ingest: at K_fresh=4000 against n0=30k it
    burned ~18 s per concept doing nothing but building sets of existing
    ids. The counter is initialised lazily from the current graph state
    (so existing IDs from disk are respected) and bumped on every issue.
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
    """Enter ``node`` into G under ``fid``, and into its class's index when
    the graph keeps one."""
    graph.nodes[fid] = node
    if graph.objects_by_class:
        graph.objects_by_class.setdefault(node.class_name, {})[fid] = node


def _add_evidence_ref(node: MapObject, evidence_id: str | None) -> None:
    """Reference the observation that saw ``node``, once."""
    if evidence_id is not None and evidence_id not in node.evidence_refs:
        node.evidence_refs.append(evidence_id)


def _count(out_stats: dict | None, key: str, n: int) -> None:
    """Add ``n`` to the caller's ``out_stats[key]``, when it asked for stats."""
    if out_stats is not None:
        out_stats[key] = int(out_stats.get(key, 0)) + n


# ---------------------------------------------------------------------------
# Untracked detections: one frame's batch
# ---------------------------------------------------------------------------


def upsert_detected(
    graph: ObjectGraph,
    node: MapObject,
    *,
    dedup_radius_m: float = 3.0,
    iou_threshold: float = 0.3,
    now: float | None = None,
    step_index: int | None = None,
    evidence_id: str | None = None,
    grid_shape: tuple[int, int] | None = None,
    cells_hint: list[list[int]] | None = None,
) -> str:
    """Insert or merge a single detected node. Returns the resolved id.

    Convenience wrapper that forwards to :func:`upsert_detected_batch`.
    """
    ids = upsert_detected_batch(
        graph,
        [node],
        dedup_radius_m=dedup_radius_m,
        iou_threshold=iou_threshold,
        now=now,
        step_index=step_index,
        evidence_ids=[evidence_id],
        grid_shape=grid_shape,
        cells_hints=[cells_hint],
    )
    return ids[0]


def upsert_detected_batch(
    graph: ObjectGraph,
    nodes: Iterable[MapObject],
    *,
    dedup_radius_m: float = 3.0,
    iou_threshold: float = 0.3,
    now: float | None = None,
    step_index: int | None = None,
    evidence_ids: list[str | None] | None = None,
    grid_shape: tuple[int, int] | None = None,
    cells_hints: list[list[list[int]] | None] | None = None,
    out_stats: dict | None = None,
) -> list[str]:
    """Upsert one frame's worth of detections.

    Matches each node against the current graph (match), folds a match
    into its node (merge) or enters the node as a new one (insert), then
    adds the new nodes' footprints to the mask cache as one batch and
    builds their relations (relation update). Edges land both in
    ``graph.edges`` (dict-of-lists for consumer queries) and
    ``graph._edge_columns`` (packed form so ``save_graph`` can persist the
    session to disk).

    Prebake nodes are never mutated; dedup matches only detected nodes
    of the same class, so repeat observations merge onto their own
    running aggregates.
    """
    nodes_list: list[MapObject] = list(nodes)
    if not nodes_list:
        if out_stats is not None:
            out_stats.setdefault("n_submitted", 0)
            out_stats.setdefault("n_inserted", 0)
            out_stats.setdefault("n_deduped", 0)
        return []
    # Thread safety: when multiple callers ingest into the same shared
    # runtime graph, a caller can install ``graph.__dict__["_upsert_lock"]``
    # before fanning out; it is acquired here so every mutation of
    # ``graph.nodes`` / ``edges`` / the mask cache is serialised. With no
    # lock present (single-threaded callers, tests, the perception path)
    # this is a no-op via nullcontext.
    lock = graph.__dict__.get("_upsert_lock")
    cm = lock if lock is not None else contextlib.nullcontext()
    with cm:
        return _upsert_detected_batch_locked(
            graph,
            nodes_list,
            dedup_radius_m=dedup_radius_m,
            iou_threshold=iou_threshold,
            now=now,
            step_index=step_index,
            evidence_ids=evidence_ids,
            grid_shape=grid_shape,
            cells_hints=cells_hints,
            out_stats=out_stats,
        )


def _upsert_detected_batch_locked(
    graph: ObjectGraph,
    nodes_list: list[MapObject],
    *,
    dedup_radius_m: float,
    iou_threshold: float,
    now: float | None,
    step_index: int | None,
    evidence_ids: list[str | None] | None,
    grid_shape: tuple[int, int] | None,
    cells_hints: list[list[list[int]] | None] | None,
    out_stats: dict | None,
) -> list[str]:
    """Body of :func:`upsert_detected_batch`, run under the optional
    ``_upsert_lock``: match, merge or insert each node in batch order,
    then the relation update for every node inserted."""
    _count(out_stats, "n_submitted", len(nodes_list))
    # Any path that adds or merges nodes through this function moves
    # centroids, so the cached centroid kd-tree on the graph is stale. Force
    # a rebuild on the next ``graph.proximity()`` query.
    graph.invalidate_proximity_index()
    evs = evidence_ids or [None] * len(nodes_list)
    hints = cells_hints or [None] * len(nodes_list)
    assert len(evs) == len(nodes_list), "evidence_ids must align with nodes"
    assert len(hints) == len(nodes_list), "cells_hints must align with nodes"

    now = now if now is not None else time.time()
    _stamp_sighting(nodes_list, now)
    if step_index is not None:
        graph.step_index = step_index
        graph.tau = now

    cache = _ensure_mask_cache(graph, grid_shape=grid_shape)

    # Every centroid-radius match of this upsert is decided up front: one
    # ``cKDTree.query`` per class against the nodes already present, and one
    # ``query_pairs`` per class for each new node's earliest sibling in the
    # batch, so the per-node loop below is a pair of dict lookups (the
    # cambridge 'building' fold's dedup went from ~1.5 s to ~10 ms).
    dedup = DedupClassBucket(graph)
    dedup.prepare_static(nodes_list, dedup_radius_m=dedup_radius_m)
    within_batch = dedup.prepare_within_batch(nodes_list, dedup_radius_m=dedup_radius_m)

    resolved_ids: list[str] = []
    fresh: list[tuple[MapObject, list[list[int]] | None]] = []
    n_deduped = 0
    for batch_idx, (node, ev, hint) in enumerate(zip(nodes_list, evs, hints)):
        matched = match_detection(
            dedup,
            node,
            batch_idx=batch_idx,
            within_batch=within_batch,
            resolved_ids=resolved_ids,
            iou_threshold=iou_threshold,
            cache=cache,
        )
        if matched is not None:
            existing = graph.nodes[matched]
            _merge_observation(existing, node, now)
            _add_evidence_ref(existing, ev)
            resolved_ids.append(matched)
            n_deduped += 1
            continue
        fid = _insert_detected_node(graph, node, ev)
        fresh.append((node, hint))
        resolved_ids.append(fid)
        # Later nodes of this batch can re-identify against this one by
        # mask IoU; within-batch centroid dedup is already decided above.
        dedup.add(fid, node)

    if fresh:
        _insert_detected_nodes(graph, cache, fresh)
    _count(out_stats, "n_inserted", len(fresh))
    _count(out_stats, "n_deduped", n_deduped)
    return resolved_ids


def _stamp_sighting(nodes: list[MapObject], now: float) -> None:
    """Stamp each submitted node as seen at ``now``: its first sighting if
    it has none, at least one observation. Only runtime nodes are accepted."""
    for node in nodes:
        if node.provenance != "detected":
            raise ValueError(
                "upsert_detected_batch only accepts provenance='detected' nodes"
            )
        if node.first_seen_t is None:
            node.first_seen_t = now
        node.last_seen_t = now
        if node.observation_count == 0:
            node.observation_count = 1


def _merge_observation(existing: MapObject, new: MapObject, now: float) -> None:
    """Merge: fold a repeat observation of the same object into its node.

    Confidence is a running average so a single weak frame cannot collapse
    a well-supported detection, and a lucky strong frame cannot elevate a
    flake. ``observation_count`` counts merged frames so consumers can
    weigh ``confidence x observation_count`` as the true support strength.
    """
    existing.last_seen_t = now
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


def _insert_detected_node(graph: ObjectGraph, node: MapObject, evidence_id: str | None) -> str:
    """Insert: enter an unmatched detection into G as a new runtime node,
    ``detected_<N>``. Its footprint and relations follow, for the whole
    batch at once (:func:`_insert_detected_nodes`)."""
    fid = _next_detected_id(graph)
    node.id = fid
    _add_evidence_ref(node, evidence_id)
    _add_to_graph(graph, fid, node)
    return fid


def _insert_detected_nodes(
    graph: ObjectGraph, cache: MaskCache, fresh: list[tuple[MapObject, list[list[int]] | None]]
) -> None:
    """The batch's new nodes, each with its footprint hint, into the mask
    cache, then their relations.

    Footprints are cell lists, from the hint else the bbox, by the rule the
    rasterising version used (the ``(K, H, W)`` bool buffer it built cost
    ~800 MB of zero-init for one 'vegetation' concept at city scale). The
    rows go into the cache in one vectorised block (capacity grows once),
    and since they are then in the cache's cell index, the relation update
    queries each one's grid neighbourhood rather than scoring it against
    every existing row. A merge into a new node later in its batch moves
    none of what its row is built from (footprint, centroid, cell count).
    """
    shape = cache.grid_shape
    cells = [cells_from_source(hint, node.bbox, shape) for node, hint in fresh]
    # The first index the batch will occupy.
    n0 = cache._n
    cache.add_batch(
        [node.id for node, _ in fresh],
        cells,
        np.asarray([(float(n.centroid[0]), float(n.centroid[1])) for n, _ in fresh], dtype=np.float32),
        np.asarray([int(n.cell_count) for n, _ in fresh], dtype=np.int64),
    )
    emit_edges_for_rows(graph, cache, np.arange(n0, n0 + len(fresh)))
    # Seed empty edge lists for any newly inserted nodes that did not
    # pick up any neighbours; keeps ``graph.edges[fid]`` defined.
    for node, _ in fresh:
        graph.edges.setdefault(node.id, [])


# ---------------------------------------------------------------------------
# Tracked detections: a full ground mask per track, re-identified across frames
# ---------------------------------------------------------------------------


# Z depth for the 3D MaskBelief grid_shape. 200 * 0.5 m = 100 m, covers
# the tallest CityNav tile envelopes (Birmingham buildings, Cambridge
# towers) with margin. The Bayesian update doesn't depend on grid_shape
# (it works in bbox-local coordinates); this only sizes dense buffers.
_DEFAULT_Z_DEPTH = 200


def _fine_grid_shape(cache: MaskCache) -> tuple[int, int, int]:
    """Compute ``(D, H_fine, W_fine)`` for the 3D MaskBelief grid: 4x the
    2 m cache grid (the canonical 2 m -> 0.5 m fine scale)."""
    H, W = cache.grid_shape
    fine_scale = 4
    return (_DEFAULT_Z_DEPTH, H * fine_scale, W * fine_scale)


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


def _fold_voxels(
    prior: tuple | None,
    voxel_set: np.ndarray,
    *,
    confidence: float,
    cache: MaskCache,
    shrink_on_miss: bool,
) -> MaskBelief:
    """The node's 3D mask belief with this frame's voxels folded in
    (:func:`update_mask_belief`); ``prior`` is the node's stored belief,
    ``None`` for a first sighting."""
    fine_grid_shape = _fine_grid_shape(cache)
    prior_belief = (
        MaskBelief.from_sparse_serializable(prior, fine_grid_shape) if prior is not None else None
    )
    return update_mask_belief(
        prior_belief,
        voxel_set,
        confidence=confidence,
        grid_shape=fine_grid_shape,
        shrink_on_miss=shrink_on_miss,
    )


def _set_voxel_z_range(node: MapObject, voxel_z_range: tuple[float, float] | None) -> None:
    if voxel_z_range is not None:
        node.voxel_z_range = (float(voxel_z_range[0]), float(voxel_z_range[1]))


def _insert_tracked_node(
    graph: ObjectGraph,
    cache: MaskCache,
    base_node: MapObject,
    *,
    track_id: str,
    footprint: _Footprint,
    confidence: float,
    now: float,
    evidence_id: str | None,
    belief: MaskBelief | None,
    voxel_z_range: tuple[float, float] | None,
) -> str:
    """Insert: a track no runtime node holds becomes a new ``detected_<N>``
    node, its geometry and first evidence set from this frame, its row
    added to the mask cache and its relations built against the rest of
    the graph. Returns the new id."""
    fid = _next_detected_id(graph)
    base_node.id = fid
    base_node.track_id = track_id
    base_node.provenance = "detected"
    base_node.centroid = footprint.centroid
    base_node.bbox = footprint.bbox
    base_node.cell_count = footprint.cell_count
    base_node.confidence = float(confidence)
    base_node.observation_count = 1
    base_node.first_seen_t = now
    base_node.last_seen_t = now
    _add_evidence_ref(base_node, evidence_id)
    if belief is not None:
        base_node.mask_belief = belief.to_sparse_serializable()
    _set_voxel_z_range(base_node, voxel_z_range)
    _add_to_graph(graph, fid, base_node)

    cache.add(
        fid,
        footprint.cells,
        centroid=(float(footprint.centroid[0]), float(footprint.centroid[1])),
        cell_count=footprint.cell_count,
    )
    emit_edges_for_rows(graph, cache, np.array([cache._fid_to_idx[fid]]))
    graph.edges.setdefault(fid, [])
    return fid


def _adopt_track(node: MapObject, track_id: str, base_node: MapObject) -> None:
    """Pin the current frame's ``track_id`` and projected cells on the node
    a track re-identified to. SAM 3.1 video churns its integer ids and the
    IoU fallback may have matched under a churned id; pinning the latest id
    keeps the next frame's exact-match fast path live."""
    node.track_id = track_id
    if getattr(base_node, "cells", None) is not None:
        node.cells = base_node.cells


def _refresh_tracked_node(
    node: MapObject,
    observed: MapObject,
    *,
    footprint: _Footprint,
    confidence: float,
    now: float,
    evidence_id: str | None,
    belief: MaskBelief | None,
    voxel_z_range: tuple[float, float] | None,
) -> None:
    """Merge: a re-observed track refines its node. The footprint is the
    latest frame's, the confidence a running mean over the observations,
    ``observed``'s attribute reads (its colour among them) join the node's
    votes, and this frame's evidence and mask belief are added."""
    node.centroid = footprint.centroid
    node.bbox = footprint.bbox
    node.cell_count = footprint.cell_count
    node.observation_count += 1
    n_obs = node.observation_count
    node.confidence = (
        (node.confidence * (n_obs - 1) + float(confidence)) / n_obs
        if n_obs > 0
        else float(confidence)
    )
    node.last_seen_t = now
    _add_attribute_votes(node, observed)
    _add_evidence_ref(node, evidence_id)
    if belief is not None:
        node.mask_belief = belief.to_sparse_serializable()
    _set_voxel_z_range(node, voxel_z_range)


def _replace_cache_row(cache: MaskCache, fid: str, footprint: _Footprint) -> None:
    """The node's mask-cache row takes the latest footprint, in place (the
    row index, which the packed edge columns point at, is kept)."""
    cache.replace(
        fid,
        footprint.cells,
        centroid=(float(footprint.centroid[0]), float(footprint.centroid[1])),
        cell_count=footprint.cell_count,
    )


def upsert_tracked_detected(
    graph: ObjectGraph,
    *,
    track_id: str,
    base_node: MapObject,
    grid_mask: np.ndarray,
    confidence: float,
    now: float | None = None,
    evidence_id: str | None = None,
    grid_shape: tuple[int, int] | None = None,
    shrink_on_miss: bool = False,
    voxel_set: np.ndarray | None = None,
    voxel_z_range: tuple[float, float] | None = None,
) -> str:
    """Upsert a tracked detection with a full ground mask.

    Match: the track's runtime node by 3D voxel coverage when the
    detection carries voxels (folding them into the Bayesian
    :class:`MaskBelief`), else by track id then footprint IoU. Insert: a
    first sighting allocates a new ``detected_*`` node, pushes its mask
    into the ``MaskCache`` and builds its relations against the rest of
    the graph. Merge: a repeat sighting refines the existing node, replaces
    its ``MaskCache`` row in place, purges its stale edges and re-emits
    them against the current graph (the relation update).

    ``base_node`` carries the class/tags/label for fresh
    inserts; its centroid and mask are overwritten from ``grid_mask`` so
    the caller doesn't have to pre-populate them.
    """
    if base_node.provenance != "detected":
        raise ValueError(
            "upsert_tracked_detected only accepts provenance='detected' nodes"
        )

    cache = _ensure_mask_cache(graph, grid_shape=grid_shape)
    now = now if now is not None else time.time()
    H, W = cache.grid_shape

    if grid_mask.shape != (H, W):
        raise ValueError(f"grid_mask shape {grid_mask.shape} != cache grid {(H, W)}")

    # Either branch below moves a centroid (fresh insert or repeat-sighting
    # mask update), so the cached centroid kd-tree is stale.
    graph.invalidate_proximity_index()

    belief: MaskBelief | None = None
    if has_voxels(voxel_set, voxel_z_range):
        existing_fid, _ = _find_track_3d(
            graph,
            track_id,
            class_name=base_node.class_name,
            voxel_set=voxel_set,
            voxel_z_range=voxel_z_range,
        )
        prior = graph.nodes[existing_fid].mask_belief if existing_fid is not None else None
        belief = _fold_voxels(
            prior, voxel_set, confidence=confidence, cache=cache, shrink_on_miss=shrink_on_miss
        )
    else:
        # A detection without 3D voxels produces no mask_belief; that
        # field stays ``None`` on the node.
        existing_fid = _find_track(
            graph,
            track_id,
            cells=getattr(base_node, "cells", None),
            class_name=base_node.class_name,
        )

    # The MaskCache consumes the 2 m hard mask, independent of the 3D
    # mask_belief: ``grid_mask`` is the frame's projection at the cache grid.
    footprint = _footprint(grid_mask, cache)
    if footprint is None:
        # Observation and belief both empty; nothing to upsert.
        return existing_fid or ""

    if existing_fid is None:
        return _insert_tracked_node(
            graph,
            cache,
            base_node,
            track_id=track_id,
            footprint=footprint,
            confidence=confidence,
            now=now,
            evidence_id=evidence_id,
            belief=belief,
            voxel_z_range=voxel_z_range,
        )

    node = graph.nodes[existing_fid]
    _adopt_track(node, track_id, base_node)
    _refresh_tracked_node(
        node,
        base_node,
        footprint=footprint,
        confidence=confidence,
        now=now,
        evidence_id=evidence_id,
        belief=belief,
        voxel_z_range=voxel_z_range,
    )
    _replace_cache_row(cache, existing_fid, footprint)
    purge_edges(graph, cache, [existing_fid])
    emit_edges_for_rows(graph, cache, np.array([cache._fid_to_idx[existing_fid]]))
    return existing_fid


def upsert_tracked_detected_batch(
    graph: ObjectGraph,
    replaces: list[dict],
    *,
    grid_shape: tuple[int, int] | None = None,
    shrink_on_miss: bool = False,
) -> list[str]:
    """Apply multiple tracked-detection replaces as one edge-recompute pass.

    ``replaces`` is a list of dicts, each with the kwargs that
    :func:`upsert_tracked_detected` consumes (``track_id``, ``base_node``,
    ``grid_mask``, ``confidence``, ``now``, ``evidence_id``,
    ``voxel_set``, ``voxel_z_range``). The steps:

    1. match every replace against the graph as it stood (``_match_tracks``);
    2. insert the first sightings one at a time through
       :func:`upsert_tracked_detected` (K=1 is already optimal for a new
       insertion; batching would emit new-vs-new edges that the sequential
       loop doesn't, breaking parity with the bake);
    3. merge every repeat sighting into its node and its cache row
       (``_merge_repeat_tracks``);
    4. one relation update over every replaced row: one batched purge, one
       ``sparse_edges_for_rows`` call, which emits each pair once even when
       both of its ends were replaced.

    Returns the node ids in input order (one per replace). Produces the
    same final edge set as looping :func:`upsert_tracked_detected`
    sequentially: each single call purges prior-track edges and recomputes
    with the latest masks, and the batch computes every edge against the
    fully updated cache.
    """
    if not replaces:
        return []
    # The batched path mutates centroids on every repeat replace and inserts
    # new nodes via the fresh-call fall-through; either invalidates the
    # cached centroid kd-tree.
    graph.invalidate_proximity_index()

    cache = _ensure_mask_cache(graph, grid_shape=grid_shape)

    fresh, repeat = _match_tracks(graph, replaces)
    results: dict[int, str] = {}
    for idx in fresh:
        results[idx] = _upsert_one_track(
            graph, replaces[idx], grid_shape=grid_shape, shrink_on_miss=shrink_on_miss
        )
    if not repeat:
        return [results[i] for i in range(len(replaces))]

    replaced_indices, replaced_fids = _merge_repeat_tracks(
        graph, cache, replaces, repeat, shrink_on_miss=shrink_on_miss
    )

    # One batched purge over all replaced fids; avoids the per-track
    # linear scan of graph.edges that dominated the profile before B6.
    purge_edges(graph, cache, replaced_fids)

    if not replaced_indices:
        # All repeats had empty masks after belief update; still record
        # fids for the caller.
        for idx in repeat:
            results[idx] = _find_track(graph, replaces[idx]["track_id"]) or ""
        return [results[i] for i in range(len(replaces))]

    emit_edges_for_rows(graph, cache, np.array(replaced_indices, dtype=np.int32))

    # Record the repeat fids back into results at their original indices,
    # in order: each repeat takes the next replaced fid. (A repeat whose
    # mask was empty replaced no row, so the repeats after it read one fid
    # ahead and the last reads "".)
    repeat_iter = iter(replaced_fids)
    for idx in repeat:
        results[idx] = next(repeat_iter, "")
    return [results.get(i, "") for i in range(len(replaces))]


def _match_tracks(graph: ObjectGraph, replaces: list[dict]) -> tuple[list[int], list[int]]:
    """Match: split ``replaces`` into first sightings and repeat sightings,
    by index, against the graph as it stands before any of them lands.

    Each replace's match is stamped on it as ``_existing_fid`` so the merge
    step reuses it. The inserts that run in between mutate the graph (add
    nodes, move ``track_id`` and footprints), so a second lookup is not
    guaranteed to reproduce this split and is never made.
    """
    fresh: list[int] = []
    repeat: list[int] = []
    for idx, r in enumerate(replaces):
        existing = find_existing_track(graph, r)
        r["_existing_fid"] = existing
        (fresh if existing is None else repeat).append(idx)
    return fresh, repeat


def _upsert_one_track(
    graph: ObjectGraph, r: dict, *, grid_shape: tuple[int, int] | None, shrink_on_miss: bool
) -> str:
    """One replace through the single-detection path."""
    return upsert_tracked_detected(
        graph,
        track_id=r["track_id"],
        base_node=r["base_node"],
        grid_mask=r["grid_mask"],
        confidence=r["confidence"],
        now=r.get("now"),
        evidence_id=r.get("evidence_id"),
        grid_shape=grid_shape,
        shrink_on_miss=shrink_on_miss,
        voxel_set=r.get("voxel_set"),
        voxel_z_range=r.get("voxel_z_range"),
    )


def _merge_repeat_tracks(
    graph: ObjectGraph,
    cache: MaskCache,
    replaces: list[dict],
    repeat: list[int],
    *,
    shrink_on_miss: bool,
) -> tuple[list[int], list[str]]:
    """Merge: every repeat sighting refines its node and replaces its
    mask-cache row in place. Returns the replaced cache rows and their fids,
    for the batch's one relation update. A repeat whose mask is empty adopts
    its track id and changes nothing else.

    A repeat's node is the one ``_match_tracks`` found, and is still in G:
    the inserts that ran since only add nodes.
    """
    H, W = cache.grid_shape
    replaced_indices: list[int] = []
    replaced_fids: list[str] = []
    for idx in repeat:
        r = replaces[idx]
        existing_fid = r["_existing_fid"]
        node = graph.nodes[existing_fid]
        _adopt_track(node, r["track_id"], r["base_node"])

        grid_mask = r["grid_mask"]
        if grid_mask.shape != (H, W):
            raise ValueError(
                f"grid_mask shape {grid_mask.shape} != cache grid {(H, W)}"
            )
        confidence = float(r["confidence"])
        now = r.get("now")
        now = now if now is not None else time.time()

        voxel_set = r.get("voxel_set")
        voxel_z_range = r.get("voxel_z_range")
        belief: MaskBelief | None = None
        if has_voxels(voxel_set, voxel_z_range):
            belief = _fold_voxels(
                node.mask_belief,
                voxel_set,
                confidence=confidence,
                cache=cache,
                shrink_on_miss=shrink_on_miss,
            )
        footprint = _footprint(grid_mask, cache)
        if footprint is None:
            continue

        _refresh_tracked_node(
            node,
            r["base_node"],
            footprint=footprint,
            confidence=confidence,
            now=now,
            evidence_id=r.get("evidence_id"),
            belief=belief,
            voxel_z_range=voxel_z_range,
        )
        _replace_cache_row(cache, existing_fid, footprint)
        replaced_indices.append(cache._fid_to_idx[existing_fid])
        replaced_fids.append(existing_fid)
    return replaced_indices, replaced_fids
