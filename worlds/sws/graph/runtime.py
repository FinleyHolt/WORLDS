"""Runtime graph mutation; shares the GPU edge-build path with the bake.

Detected-node insertion runs the same mask-based rule table that
``build_object_graph`` uses offline: overlap + dilation counts from a
tile-streamed matmul, classified into contains / overlaps / adjacent /
None, plus centroid distance and cardinal direction. The only tag that
separates a runtime node from a prebake node is
``MapObject.provenance="detected"`` plus its per-observation counters
(``first_seen_t``, ``last_seen_t``, ``observation_count``,
``confidence``, ``semantic_attributes`` running aggregates).

To avoid recomputing the N^2 bake each upsert, footprints from the bake
are cached on ``ObjectGraph._mask_cache``. Each upsert extends the cache
by K new rows and scores each one against its grid neighbourhood via
:func:`worlds.sws.graph.edge_ops.sparse_edges_for_rows`, so per-upsert
cost does not grow with the size of the mapped area. Incremental edges
append to a cached ``graph._edge_columns`` so a LazyEdgeDict still
materialises them on demand, so consumers iterate ``graph.edges[fid]``
without knowing whether a node came from the bake or runtime.
"""

from __future__ import annotations

import contextlib
import logging
import math
import time
from typing import Any, Iterable

import numpy as np

log = logging.getLogger(__name__)

from worlds.sws.graph.edge_ops import CARDINAL_ORDER, _REL_CODE_TO_NAME, concat_edge_columns, sparse_edges_for_rows
from worlds.sws.graph.classmap import (
    coverage_metrics,
    voxel_z_range as _voxel_set_z_range,
    z_ranges_compatible,
)
from worlds.sws.graph.mask_belief import (
    MaskBelief,
    update_mask_belief,
)
from worlds.sws.graph.mask_cache import MaskCache, attach_mask_cache, cells_from_source, get_mask_cache, infer_grid_shape
from worlds.sws.graph.model import MapObject, ObjectGraph, SpatialEdge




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


def _cells_for_detected_node(node: MapObject, H: int, W: int) -> np.ndarray:
    """Sorted flat cell ids for ``node.cells``, or its bbox fallback.

    Detected nodes that arrive with the perception adapter's
    ``tile_cells`` populated give a tight footprint; nodes carrying only
    a bbox give the filled rectangle (conservative). A cell list whose
    entries all fall outside the grid falls through to the bbox, which
    is what the rasterising version it replaced did.
    """
    cells = getattr(node, "cells", None)
    if cells is not None:
        cells_arr = np.asarray(cells, dtype=np.int64).reshape(-1, 2)
        if cells_arr.size:
            rs = cells_arr[:, 0]
            cs = cells_arr[:, 1]
            valid = (rs >= 0) & (rs < H) & (cs >= 0) & (cs < W)
            if np.any(valid):
                return np.unique((rs[valid] * W + cs[valid]).astype(np.int32))
    return cells_from_source(None, node.bbox, (H, W))


def _cosine(a: list[float], b: list[float]) -> float:
    num = sum(x * y for x, y in zip(a, b))
    da = math.sqrt(sum(x * x for x in a))
    db = math.sqrt(sum(y * y for y in b))
    if da == 0.0 or db == 0.0:
        return 0.0
    return num / (da * db)


def _merge_observation(existing: MapObject, new: MapObject, now: float) -> None:
    """Fold a repeat observation of the same object into the existing node.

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
    if existing.embedding is None and new.embedding is not None:
        existing.embedding = list(new.embedding)
    for key, observed in new.semantic_attributes.items():
        bucket = existing.semantic_attributes.setdefault(key, {})
        if isinstance(observed, dict):
            for value, count in observed.items():
                bucket[value] = bucket.get(value, 0) + int(count)
        else:
            value = str(observed)
            bucket[value] = bucket.get(value, 0) + 1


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


class _DedupClassBucket:
    """Class-bucketed snapshot of detected centroids for batched dedup.

    Per class, the centroids of detected nodes already present at
    construction (the *static* bucket) live in a precomputed
    :class:`scipy.spatial.cKDTree`, so per-new-node lookup is one
    O(log N) tree query instead of an O(N) ``np.linalg.norm`` scan.
    Within-batch fresh inserts (siblings appended via :meth:`add`
    during the upsert pass) accumulate in a small linear-scan list
    that the matcher checks alongside the tree, giving the matcher
    order-sensitive semantics (earliest sibling wins on a tie).
    """

    def __init__(self, graph: ObjectGraph) -> None:
        self._cell_size_m: float = float(graph.cell_size_m)
        # Static bucket (filled once at __init__).
        self._static_cents: dict[str, np.ndarray] = {}
        self._static_fids: dict[str, list[str]] = {}
        self._static_trees: dict[str, Any] = {}
        # Fresh-within-batch bucket (appended during ``add``).
        self._fresh_cents: dict[str, list[tuple[float, float]]] = {}
        self._fresh_fids: dict[str, list[str]] = {}
        # Cache embedding-bearing detected entries per class for the
        # rare embedding-similarity merge path. Most detections have
        # ``embedding=None`` so this stays small.
        self._embeds: dict[str, list[tuple[str, list[float]]]] = {}
        # Class-bucketed detected-fid list for mask-IoU re-identification.
        # ``match_by_iou`` rasterises the new node's cells into a flat
        # mask and asks the MaskCache for IoU against every cached row;
        # this bucket scopes the lookup to within-class candidates so an
        # incompatible-class overlap doesn't get folded.
        self._class_to_detected_fids: dict[str, list[str]] = {}
        # Pre-batched static-side match cache, populated by
        # :meth:`prepare_static`. Keyed by ``id(node)`` so the
        # per-detection :meth:`match` hot path is a dict lookup
        # instead of a tree query. ``(fid_or_None, d_cells_or_inf)``.
        self._static_match_cache: dict[int, tuple[str | None, float]] = {}
        per_class_cents: dict[str, list[tuple[float, float]]] = {}
        for fid, n in graph.nodes.items():
            if n.provenance != "detected":
                continue
            cls = n.class_name
            per_class_cents.setdefault(cls, []).append(
                (float(n.centroid[0]), float(n.centroid[1]))
            )
            self._static_fids.setdefault(cls, []).append(fid)
            if n.embedding is not None:
                self._embeds.setdefault(cls, []).append((fid, list(n.embedding)))
            self._class_to_detected_fids.setdefault(cls, []).append(fid)
        # Build per-class kdtrees. ``cKDTree`` is the C-implemented
        # variant; ~1 ms for a few thousand points and dominates the
        # downstream query cost.
        try:
            from scipy.spatial import cKDTree as _cKDTree
        except ImportError:  # pragma: no cover - scipy is a hard dep
            _cKDTree = None  # type: ignore[assignment]
        for cls, cents in per_class_cents.items():
            arr = np.asarray(cents, dtype=np.float32)
            self._static_cents[cls] = arr
            self._static_trees[cls] = (
                _cKDTree(arr) if _cKDTree is not None and arr.size else None
            )

    def prepare_static(
        self, nodes: Iterable[MapObject], *, dedup_radius_m: float
    ) -> None:
        """Pre-compute static-bucket nearest-neighbour matches for every
        node in one batched ``cKDTree.query`` per class.

        Called once by :func:`_upsert_detected_batch_locked` before the
        per-node loop so that the inner :meth:`match` is a dict lookup.
        Each ``cKDTree.query(targets, k=1, distance_upper_bound=r)``
        runs in C and replaces ``len(nodes)`` Python tree calls with one
        per class. Empirically ~15x faster on the building/gray-building
        workload (1.5 s -> ~100 ms).
        """
        radius_cells = float(dedup_radius_m) / self._cell_size_m
        # Group node indices by class.
        by_cls: dict[str, list[tuple[int, MapObject]]] = {}
        for node in nodes:
            by_cls.setdefault(node.class_name, []).append((id(node), node))
        for cls, items in by_cls.items():
            tree = self._static_trees.get(cls)
            if tree is None:
                for nid, _ in items:
                    self._static_match_cache[nid] = (None, float("inf"))
                continue
            targets = np.asarray(
                [(float(n.centroid[0]), float(n.centroid[1])) for _, n in items],
                dtype=np.float32,
            )
            ds, ids = tree.query(targets, k=1, distance_upper_bound=radius_cells)
            fids = self._static_fids[cls]
            n_static = len(fids)
            for k, (nid, _) in enumerate(items):
                d_f = float(ds[k])
                if np.isfinite(d_f):
                    idx = int(ids[k])
                    if 0 <= idx < n_static:
                        self._static_match_cache[nid] = (fids[idx], d_f)
                        continue
                self._static_match_cache[nid] = (None, float("inf"))

    def prepare_within_batch(
        self,
        nodes: list[MapObject],
        *,
        dedup_radius_m: float,
    ) -> dict[int, tuple[int, float]]:
        """Pre-compute within-batch sibling dedup using one
        ``cKDTree.query_pairs`` per class.

        Returns a mapping ``batch_index -> (earliest_j, d_cells)``:
        for each node ``j`` whose centroid is within ``dedup_radius_m``
        of an earlier node ``i < j`` in this batch, the lowest such
        ``i`` (earliest-sibling-wins semantics).

        One ``query_pairs`` per class replaces a per-node O(N_fresh)
        ``np.linalg.norm`` rescan, saving ~1.4 s on the cambridge
        'building' workload (3478 detections, K^2 fresh scans = ~12M ops
        -> one ``query_pairs`` per class).
        """
        out: dict[int, tuple[int, float]] = {}
        radius_cells = float(dedup_radius_m) / self._cell_size_m
        try:
            from scipy.spatial import cKDTree as _cKDTree
        except ImportError:  # pragma: no cover
            return out
        by_cls: dict[str, list[int]] = {}
        for i, n in enumerate(nodes):
            by_cls.setdefault(n.class_name, []).append(i)
        for cls, idxs in by_cls.items():
            if len(idxs) < 2:
                continue
            cents = np.asarray(
                [
                    (float(nodes[i].centroid[0]), float(nodes[i].centroid[1]))
                    for i in idxs
                ],
                dtype=np.float32,
            )
            tree = _cKDTree(cents)
            pairs = tree.query_pairs(r=radius_cells, output_type="ndarray")
            if pairs.size == 0:
                continue
            # ``query_pairs`` returns rows (i, j) with i < j (locally).
            # Map back to global batch indices and keep the earliest i
            # per j via an ``argmin`` over the ascending-order fresh
            # bucket, returning the earliest insert at min distance.
            for row in pairs:
                il, jl = int(row[0]), int(row[1])
                ig = idxs[il]
                jg = idxs[jl]
                d = float(np.linalg.norm(cents[il] - cents[jl]))
                existing = out.get(jg)
                if existing is None or ig < existing[0]:
                    out[jg] = (ig, d)
        return out

    def match(
        self,
        node: MapObject,
        *,
        dedup_radius_m: float,
        embedding_sim_thresh: float | None,
    ) -> str | None:
        cls = node.class_name
        radius_cells = float(dedup_radius_m) / self._cell_size_m
        best_fid: str | None = None

        # Static bucket: O(1) dict lookup if the caller pre-batched via
        # :meth:`prepare_static`, otherwise fall back to a single-node
        # tree query.
        cached = self._static_match_cache.get(id(node))
        if cached is not None:
            best_fid, _ = cached
        else:
            tree = self._static_trees.get(cls)
            if tree is not None:
                target = np.asarray(node.centroid, dtype=np.float32)
                d, i = tree.query(target, k=1, distance_upper_bound=radius_cells)
                d_f = float(d)
                if np.isfinite(d_f):
                    idx = int(i)
                    if 0 <= idx < len(self._static_fids[cls]):
                        best_fid = self._static_fids[cls][idx]

        if best_fid is not None:
            return best_fid

        # Embedding-similarity fallback (rare path; embeddings are
        # mostly None on SAM detections).
        if embedding_sim_thresh is None or node.embedding is None:
            return None
        emb_rows = self._embeds.get(cls)
        if not emb_rows:
            return None
        for fid, emb in emb_rows:
            if _cosine(emb, list(node.embedding)) >= embedding_sim_thresh:
                return fid
        return None

    def match_by_iou(
        self,
        node: MapObject,
        *,
        iou_threshold: float,
        cache,
    ) -> str | None:
        """Linear-scan mask-IoU match within ``node.class_name`` bucket.

        Rasterises ``node.cells`` (or, as a fallback, ``node.bbox``)
        into a flat mask and asks the MaskCache for IoU against every
        cached row. Selects the best detected fid in the same class
        bucket whose IoU is ≥ ``iou_threshold``, or returns ``None``.
        Class bucketing handles compatibility; incompatible-class
        candidates live in different buckets, so a class-conflicting
        mask overlap naturally mints a fresh node.
        """
        bucket = self._class_to_detected_fids.get(node.class_name)
        if not bucket or cache is None:
            return None
        det_cells = _cells_for_detected_node(node, cache.H, cache.W)
        if det_cells.size == 0:
            return None
        all_iou = cache.iou_against_cells(det_cells)
        if all_iou.size == 0:
            return None
        best_fid: str | None = None
        best_iou = float(iou_threshold)
        for fid in bucket:
            idx = cache._fid_to_idx.get(fid)
            if idx is None:
                continue
            iou = float(all_iou[idx])
            if iou >= best_iou:
                best_iou = iou
                best_fid = fid
        return best_fid

    def add(self, fid: str, node: MapObject) -> None:
        """Bookkeeping for the rare embedding-similarity fallback path
        and the IoU re-identification path. Within-batch centroid dedup
        is pre-baked at the start of the upsert via
        :meth:`prepare_within_batch`, so this path does not maintain a
        per-class ``_fresh_cents`` list; maintaining one would make each
        ``match`` O(N_fresh) and dominate the 'building' fold."""
        if node.embedding is not None:
            cls = node.class_name
            self._embeds.setdefault(cls, []).append((fid, list(node.embedding)))
        self._class_to_detected_fids.setdefault(node.class_name, []).append(fid)


# A mobile object sits ON a map feature and never IS one. Matched to the
# lot it is parked on, a detected car would confirm the lot as a prior,
# redirect its own feature context to the lot, and snap to the lot in
# every receipt, so the lot is what the tour verifies and the Judge
# commits. The segmenter's label is the only place the kind survives:
# every unknown label collapses to the ``pois`` class_hint bucket.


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


def _apply_edge_columns(graph: ObjectGraph, cache: MaskCache, columns: dict) -> None:
    """Materialise packed column rows into the dict-of-lists edge store.

    The column ``src`` / ``dst`` indices point into ``cache.fids``. For
    each emitted row we rebuild a :class:`SpatialEdge` and append it to
    ``graph.edges[src_fid]``.

    Hot path at K=5000+ ingest: convert numpy columns to Python lists
    once so the per-row inner loop reads native ints/floats (~3x
    faster than per-iter ``int(col[i])`` numpy-scalar coercion).
    Output is byte-identical to the per-row ``spatial_edge_from_column_row``
    path; this is purely an interpreter-overhead fix.
    """
    n = int(columns["src"].size)
    if n == 0:
        return
    fids = cache.fids
    src_idx = columns["src"].tolist()
    dst_idx = columns["dst"].tolist()
    rels = columns["relation"].tolist()
    cents = columns["cent_dir"].tolist()
    avs_dirs = columns["avs_dir"].tolist()
    avs_confs = columns["avs_conf"].tolist()
    cent_dists = columns["cent_dist_m"].tolist()
    overlap_fracs = columns["overlap_frac"].tolist()
    avs_dists = columns["avs_dist_m"].tolist()

    isnan = math.isnan
    rel_lookup = _REL_CODE_TO_NAME
    edges = graph.edges
    for i in range(n):
        src_fid = fids[src_idx[i]]
        dst_fid = fids[dst_idx[i]]
        cent_code = cents[i]
        avs_code = avs_dirs[i]
        avs_conf = avs_confs[i]
        cent_dist = cent_dists[i]
        overlap_frac = overlap_fracs[i]
        avs_dist = avs_dists[i]
        edge = SpatialEdge(
            target_id=dst_fid,
            relation=rel_lookup.get(rels[i]),
            centroid_direction=None if cent_code < 0 else CARDINAL_ORDER[cent_code],
            avs_direction=None if avs_code < 0 else CARDINAL_ORDER[avs_code],
            avs_confidence=None if isnan(avs_conf) else avs_conf,
            centroid_distance_m=None if isnan(cent_dist) else cent_dist,
            overlap_fraction=None if isnan(overlap_frac) else overlap_frac,
            avs_distance_m=None if isnan(avs_dist) else avs_dist,
        )
        lst = edges.get(src_fid)
        if lst is None:
            edges[src_fid] = [edge]
        else:
            lst.append(edge)


def _append_edge_columns_cache(graph: ObjectGraph, new_columns: dict) -> None:
    """Append incrementally computed columns onto the graph's packed
    ``_edge_columns`` so ``save_graph`` serialises the full edge set if
    the runtime session is persisted.
    """
    if new_columns["src"].size == 0:
        return
    existing = graph.__dict__.get("_edge_columns")
    if existing is None:
        fids = (
            graph.__dict__.get("_mask_cache").fids
            if "_mask_cache" in graph.__dict__
            else list(graph.nodes.keys())
        )
        existing = {
            "fids": list(fids),
            "src": np.empty((0,), dtype=np.int32),
            "dst": np.empty((0,), dtype=np.int32),
            "relation": np.empty((0,), dtype=np.int8),
            "cent_dir": np.empty((0,), dtype=np.int8),
            "avs_dir": np.empty((0,), dtype=np.int8),
            "avs_conf": np.empty((0,), dtype=np.float32),
            "cent_dist_m": np.empty((0,), dtype=np.float32),
            "overlap_frac": np.empty((0,), dtype=np.float32),
            "avs_dist_m": np.empty((0,), dtype=np.float32),
        }
        graph.__dict__["_edge_columns"] = existing
    # Keep the fid list in sync with the mask cache after appends.
    cache = get_mask_cache(graph)
    if cache is not None:
        existing["fids"] = list(cache.fids)
    merged = concat_edge_columns(
        [
            {
                k: existing[k]
                for k in (
                    "src",
                    "dst",
                    "relation",
                    "cent_dir",
                    "avs_dir",
                    "avs_conf",
                    "cent_dist_m",
                    "overlap_frac",
                    "avs_dist_m",
                )
            },
            new_columns,
        ]
    )
    for k, v in merged.items():
        existing[k] = v


def upsert_detected(
    graph: ObjectGraph,
    node: MapObject,
    *,
    dedup_radius_m: float = 3.0,
    embedding_sim_thresh: float | None = 0.9,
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
        embedding_sim_thresh=embedding_sim_thresh,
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
    embedding_sim_thresh: float | None = 0.9,
    iou_threshold: float = 0.3,
    now: float | None = None,
    step_index: int | None = None,
    evidence_ids: list[str | None] | None = None,
    grid_shape: tuple[int, int] | None = None,
    cells_hints: list[list[list[int]] | None] | None = None,
    out_stats: dict | None = None,
) -> list[str]:
    """Upsert one frame's worth of detections.

    Runs dedup per node against the current graph, inserts fresh nodes
    into the mask cache as a batch, then calls the shared GPU edge-build
    helper on the K new rows vs N0 existing rows plus the new-vs-new
    within-batch pairs. Edges land both in ``graph.edges`` (dict-of-lists
    for consumer queries) and ``graph._edge_columns`` (packed form so
    ``save_graph`` can persist the session to disk).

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
    # runtime graph (parallel union ingest, parallel per-reasoner
    # fallback SAM calls), the caller installs ``graph.__dict__["_upsert_lock"]``
    # before fanning out. We acquire it here so every mutation of
    # ``graph.nodes`` / ``edges`` / the mask cache / etc. is
    # serialised. When no lock is present (single-threaded callers,
    # tests, perception path), this is a no-op via nullcontext.
    lock = graph.__dict__.get("_upsert_lock")
    cm = lock if lock is not None else contextlib.nullcontext()
    with cm:
        return _upsert_detected_batch_locked(
            graph,
            nodes_list,
            dedup_radius_m=dedup_radius_m,
            embedding_sim_thresh=embedding_sim_thresh,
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
    embedding_sim_thresh: float | None,
    iou_threshold: float,
    now: float | None,
    step_index: int | None,
    evidence_ids: list[str | None] | None,
    grid_shape: tuple[int, int] | None,
    cells_hints: list[list[list[int]] | None] | None,
    out_stats: dict | None,
) -> list[str]:
    """Inner body of :func:`upsert_detected_batch`, run under the
    optional ``_upsert_lock``. Splitting the body keeps the lock scope
    tight and the early-return shape unchanged."""
    if out_stats is not None:
        out_stats["n_submitted"] = int(out_stats.get("n_submitted", 0)) + len(
            nodes_list
        )
    n_deduped = 0
    n_inserted = 0
    # Any path that adds or merges nodes through this function moves
    # centroids, so the cached centroid kd-tree on the graph is stale. Force
    # a rebuild on the next ``graph.proximity()`` query.
    graph.invalidate_proximity_index()
    evs = evidence_ids or [None] * len(nodes_list)
    hints = cells_hints or [None] * len(nodes_list)
    assert len(evs) == len(nodes_list), "evidence_ids must align with nodes"
    assert len(hints) == len(nodes_list), "cells_hints must align with nodes"

    now = now if now is not None else time.time()
    for node in nodes_list:
        if node.provenance != "detected":
            raise ValueError(
                "upsert_detected_batch only accepts provenance='detected' nodes"
            )
        if node.first_seen_t is None:
            node.first_seen_t = now
        node.last_seen_t = now
        if node.observation_count == 0:
            node.observation_count = 1
    if step_index is not None:
        graph.step_index = step_index
        graph.tau = now

    cache = _ensure_mask_cache(graph, grid_shape=grid_shape)

    # Pass 1: dedup-or-fresh decisions and mask rasterization. Dedup uses a class-bucketed
    # snapshot so per-new-node matching is one ``np.linalg.norm`` over
    # same-class rows instead of a Python scan over every detected node.
    dedup = _DedupClassBucket(graph)
    # Pre-batch ALL centroid-radius dedup decisions for this upsert
    # once: one ``cKDTree.query`` per class against the static side, +
    # one ``cKDTree.query_pairs`` per class to find the earliest
    # within-batch sibling for each new node. The per-node loop below
    # is then a pair of dict lookups instead of two ``np.linalg.norm``
    # rescans, dropping the cambridge 'building' fold dedup cost from
    # ~1.5 s to ~10 ms.
    dedup.prepare_static(nodes_list, dedup_radius_m=dedup_radius_m)
    within_batch = dedup.prepare_within_batch(nodes_list, dedup_radius_m=dedup_radius_m)
    resolved_ids: list[str] = []
    fresh_nodes: list[MapObject] = []
    # Defer mask rasterization until after pass1 finishes; collect the
    # per-node ``cells_hint`` (or fallback bbox) and rasterize in one
    # batched 3D-buffer pass below. K × np.zeros((H,W)) inside the hot
    # loop was a measurable cost at K_fresh=4000.
    fresh_cells_hints: list[list[list[int]] | None] = []
    fresh_bboxes_for_mask: list[tuple[int, int, int, int]] = []
    fresh_cell_counts: list[int] = []
    fresh_centroids: list[tuple[float, float]] = []
    fresh_evs: list[str | None] = []

    for batch_idx, (node, ev, hint) in enumerate(zip(nodes_list, evs, hints)):
        # IoU-primary match for detections that carry a world-bbox. World-
        # Mask IoU is the cross-frame re-identification signal: a SAM
        # detection at oblique angle or with a partial mask can drift
        # its centroid more than ``dedup_radius_m`` while the
        # projected tile cells still overlap the prior observation.
        # Class bucketing handles incompatible classes; a "car"
        # detection whose mask overlaps an existing "building" never
        # matches because the buckets are disjoint.
        matched: str | None = None
        if node.cells is not None or node.cell_count > 1:
            matched = dedup.match_by_iou(node, iou_threshold=iou_threshold, cache=cache)
        if matched is None:
            # Combine static-cache hit + within-batch earliest sibling;
            # take whichever is closer (an ``argmin`` over the merged
            # static + fresh bucket).
            static_fid: str | None = None
            static_d = float("inf")
            cached = dedup._static_match_cache.get(id(node))
            if cached is not None:
                static_fid, static_d = cached
            wb = within_batch.get(batch_idx)
            if wb is not None:
                j_idx, j_d = wb
                if j_d < static_d:
                    # Earlier sibling is closer; use its fid (already
                    # allocated since j_idx < batch_idx).
                    matched = resolved_ids[j_idx]
                else:
                    matched = static_fid
            else:
                matched = static_fid
        if matched is None:
            # Embedding-similarity fallback (rare; embeddings are
            # mostly None on SAM detections).
            matched = dedup.match(
                node,
                dedup_radius_m=dedup_radius_m,
                embedding_sim_thresh=embedding_sim_thresh,
            )
        if matched is not None:
            existing = graph.nodes[matched]
            _merge_observation(existing, node, now)
            if ev is not None and ev not in existing.evidence_refs:
                existing.evidence_refs.append(ev)
            resolved_ids.append(matched)
            n_deduped += 1
            continue

        fid = _next_detected_id(graph)
        n_inserted += 1
        node.id = fid
        if ev is not None and ev not in node.evidence_refs:
            node.evidence_refs.append(ev)
        graph.nodes[fid] = node
        if graph.objects_by_class:
            graph.objects_by_class.setdefault(node.class_name, {})[fid] = node
        fresh_nodes.append(node)
        fresh_cells_hints.append(hint)
        fresh_bboxes_for_mask.append(node.bbox)
        fresh_cell_counts.append(int(node.cell_count))
        fresh_centroids.append((float(node.centroid[0]), float(node.centroid[1])))
        fresh_evs.append(ev)
        resolved_ids.append(fid)
        # Bookkeeping for the embedding-similarity fallback only;
        # within-batch centroid dedup is already pre-baked above.
        dedup.add(fid, node)

    # Footprints as cell lists, from the same hint-or-bbox rule the
    # rasterising version used. Building the (K_fresh, H, W) bool buffer
    # this replaces cost O(K x grid); at city scale that was ~800 MB of
    # zero-init for a single 'vegetation' concept, to carry a few dozen
    # cells per row.
    H_grid, W_grid = cache.grid_shape
    fresh_cells: list[np.ndarray] = [
        cells_from_source(hint_i, fresh_bboxes_for_mask[i], (H_grid, W_grid))
        for i, hint_i in enumerate(fresh_cells_hints)
    ]

    if not fresh_nodes:
        if out_stats is not None:
            out_stats["n_inserted"] = int(out_stats.get("n_inserted", 0)) + n_inserted
            out_stats["n_deduped"] = int(out_stats.get("n_deduped", 0)) + n_deduped
        return resolved_ids

    # Snapshot the row count before we extend with the fresh rows; it is
    # the first index the batch will occupy.
    n0 = cache._n

    K = len(fresh_nodes)
    new_centroids_arr = np.asarray(fresh_centroids, dtype=np.float32)
    new_cell_counts_arr = np.asarray(fresh_cell_counts, dtype=np.int64)

    # Push the fresh rows into the cache in one vectorised block:
    # capacity grows once, ``fids`` / ``_fid_to_idx`` extend in C-level
    # loops. Replaces the per-row ``cache.add`` loop + ``np.vstack``
    # (~1 s overhead on cambridge 'building').
    cache.add_batch(
        [n.id for n in fresh_nodes],
        fresh_cells,
        new_centroids_arr,
        new_cell_counts_arr,
    )

    # The K fresh rows are already in the cache's cell index, so the edge
    # builder queries each one's grid neighbourhood instead of scoring it
    # against all n0 existing rows. src/dst come back as cache row
    # indices directly.
    columns = sparse_edges_for_rows(
        index=cache._cell_index,
        rows=np.arange(n0, n0 + K),
        centroids=cache._centroids_buf[: n0 + K],
        cell_counts=cache._cell_counts_buf[: n0 + K],
        cell_size_m=float(graph.cell_size_m),
    )

    _apply_edge_columns(graph, cache, columns)
    _append_edge_columns_cache(graph, columns)

    # Seed empty edge lists for any newly inserted nodes that did not
    # pick up any neighbours; keeps ``graph.edges[fid]`` defined.
    for node in fresh_nodes:
        graph.edges.setdefault(node.id, [])

    if out_stats is not None:
        out_stats["n_inserted"] = int(out_stats.get("n_inserted", 0)) + n_inserted
        out_stats["n_deduped"] = int(out_stats.get("n_deduped", 0)) + n_deduped

    return resolved_ids


# ---------------------------------------------------------------------------
# Tracked upsert (mask-aware, byte-tracked across frames)
# ---------------------------------------------------------------------------


def _purge_edges_for_fids_batch(
    graph: ObjectGraph, cache: MaskCache, fids_to_purge: list[str]
) -> None:
    """Drop every edge incident to any fid in ``fids_to_purge`` in one pass.

    Equivalent to calling :func:`_purge_edges_for_fid` once per fid, but
    collapses K purges into a single columnar ``np.isin`` keep mask and
    one linear scan of already-materialised edge lists. Critical for the
    batched tracked-replace path when a frame drops K SAM masks at once.
    """
    fid_set = set(fids_to_purge)
    if not fid_set:
        return

    columns = graph.__dict__.get("_edge_columns")
    if columns is not None and columns["src"].size > 0:
        idx_list = [cache._fid_to_idx[f] for f in fid_set if f in cache._fid_to_idx]
        if idx_list:
            idx_arr = np.array(idx_list, dtype=columns["src"].dtype)
            src = columns["src"]
            dst = columns["dst"]
            keep = ~np.isin(src, idx_arr) & ~np.isin(dst, idx_arr)
            if not bool(np.all(keep)):
                for key in (
                    "src",
                    "dst",
                    "relation",
                    "cent_dir",
                    "avs_dir",
                    "avs_conf",
                    "cent_dist_m",
                    "overlap_frac",
                    "avs_dist_m",
                ):
                    columns[key] = columns[key][keep]

    edges = graph.edges
    if isinstance(edges, dict):
        for f in fid_set:
            if dict.__contains__(edges, f):
                dict.__setitem__(edges, f, [])
        for other_fid in list(dict.__iter__(edges)):
            if other_fid in fid_set:
                continue
            lst = dict.__getitem__(edges, other_fid)
            if not lst:
                continue
            filtered = [e for e in lst if e.target_id not in fid_set]
            if len(filtered) != len(lst):
                dict.__setitem__(edges, other_fid, filtered)


def _purge_edges_for_fid(graph: ObjectGraph, cache: MaskCache, fid: str) -> None:
    """Drop every edge incident to ``fid`` from the dict-of-lists store
    and from the columnar edge cache. Used before re-emitting a row's
    edges on a mask replace.

    Columnar filter runs first (source of truth for ``save_graph`` and
    for ``LazyEdgeDict``'s materialisation). The dict-of-lists side then
    only scrubs already-materialised entries; un-materialised fids stay
    cold and will rebuild from the freshly filtered columns on their next
    read. This avoids forcing the full N-fid materialisation that the
    prior O(N) scan triggered on every purge.
    """
    # Columnar side: drop rows where src or dst point at this fid's
    # index. ``cache.replace`` preserves the row index so this stays valid.
    columns = graph.__dict__.get("_edge_columns")
    if columns is not None and columns["src"].size > 0:
        idx = cache._fid_to_idx.get(fid)
        if idx is not None:
            src = columns["src"]
            dst = columns["dst"]
            keep = (src != idx) & (dst != idx)
            if not bool(np.all(keep)):
                for key in (
                    "src",
                    "dst",
                    "relation",
                    "cent_dir",
                    "avs_dir",
                    "avs_conf",
                    "cent_dist_m",
                    "overlap_frac",
                    "avs_dist_m",
                ):
                    columns[key] = columns[key][keep]

    edges = graph.edges
    if isinstance(edges, dict):
        if dict.__contains__(edges, fid):
            dict.__setitem__(edges, fid, [])
        for other_fid in list(dict.__iter__(edges)):
            if other_fid == fid:
                continue
            lst = dict.__getitem__(edges, other_fid)
            if not lst:
                continue
            filtered = [e for e in lst if e.target_id != fid]
            if len(filtered) != len(lst):
                dict.__setitem__(edges, other_fid, filtered)


# Z depth for the 3D MaskBelief grid_shape. 200 * 0.5 m = 100 m, covers
# the tallest CityNav tile envelopes (Birmingham buildings, Cambridge
# towers) with margin. The Bayesian update doesn't depend on grid_shape
# (it works in bbox-local coordinates); this only sizes dense buffers.
_DEFAULT_Z_DEPTH = 200


def _fine_grid_shape(
    cache: MaskCache,
    classmap: dict | None,
) -> tuple[int, int, int]:
    """Compute ``(D, H_fine, W_fine)`` for the 3D MaskBelief grid.

    When a classmap is attached, take ``(H_fine, W_fine)`` from its fine
    grid (``any_zmin_fine.shape``) so the lattice matches SAM voxel
    coordinates exactly. Otherwise default to 4x the 2 m cache grid (the
    canonical 2 m -> 0.5 m fine scale).
    """
    H, W = cache.grid_shape
    fine_scale = 4
    Hf, Wf = H * fine_scale, W * fine_scale
    if classmap is not None and "any_zmin_fine" in classmap:
        cm_h, cm_w = classmap["any_zmin_fine"].shape
        Hf, Wf = int(cm_h), int(cm_w)
    return (_DEFAULT_Z_DEPTH, Hf, Wf)


def upsert_tracked_detected(
    graph: ObjectGraph,
    *,
    track_id: str,
    base_node: MapObject,
    grid_mask: np.ndarray,
    cells: list[list[int]],
    confidence: float,
    frame_idx: int,
    now: float | None = None,
    evidence_id: str | None = None,
    grid_shape: tuple[int, int] | None = None,
    shrink_on_miss: bool = False,
    voxel_set: np.ndarray | None = None,
    voxel_z_range: tuple[float, float] | None = None,
    sam_label: str | None = None,
) -> str:
    """Upsert a tracked detection with a full ground mask.

    First sighting of ``track_id`` allocates a new ``detected_*`` node,
    seeds the Bayesian :class:`MaskBelief`, pushes the mask into the
    ``MaskCache``, and runs the shared edge builder for just this one
    row against the rest of the graph.

    Repeat sightings look up the existing node by ``track_id``, fold the
    frame's mask into the sparse posterior via :func:`update_mask_belief`,
    replace the ``MaskCache`` row in place, purge the node's stale edges,
    and re-emit fresh ones against the current graph state.

    ``base_node`` carries the class/tags/label/embedding for fresh
    inserts; its centroid and mask are overwritten from ``cells`` so the
    caller doesn't have to pre-populate them.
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

    classmap = _get_classmap(graph)
    track_match_info: dict = {}
    updated_belief: MaskBelief | None = None
    fine_grid_shape = _fine_grid_shape(cache, classmap)

    if voxel_set is not None and voxel_set.shape[0] > 0 and voxel_z_range is not None:
        # 3D voxel coverage path: matcher resolves the track, and the
        # observed voxel set folds into the Bayesian mask_belief.
        existing_fid, track_match_info = _find_track_3d(
            graph,
            track_id,
            voxel_set=voxel_set,
            voxel_z_range=voxel_z_range,
            sam_label=sam_label,
        )
        prior_belief: MaskBelief | None = None
        if existing_fid is not None:
            existing_node = graph.nodes[existing_fid]
            if existing_node.mask_belief is not None:
                prior_belief = MaskBelief.from_sparse_serializable(
                    existing_node.mask_belief, fine_grid_shape
                )
        updated_belief = update_mask_belief(
            prior_belief,
            voxel_set,
            confidence=confidence,
            grid_shape=fine_grid_shape,
            shrink_on_miss=shrink_on_miss,
        )
    else:
        # 2D path for observations without 3D voxels: track-id exact
        # match + mask-IoU fallback. No mask_belief produced; that field
        # stays ``None`` on the node.
        existing_fid = _find_track(
            graph,
            track_id,
            cells=getattr(base_node, "cells", None),
            class_name=base_node.class_name,
        )

    # The MaskCache still consumes a 2 m hard mask; that is independent of
    # the 3D mask_belief. ``grid_mask`` is the per-frame projection at the
    # 2 m cache grid; use it directly.
    hard_mask = np.asarray(grid_mask, dtype=bool)

    hm_rows, hm_cols = np.where(hard_mask)
    if hm_rows.size == 0:
        # Observation and belief both empty; nothing to upsert.
        return existing_fid or ""

    # np.where already produced the footprint in row-major order, which
    # is the cache's flat-cell-id order; reuse it instead of handing the
    # cache a grid to scan a second time.
    det_cells = (hm_rows * cache.W + hm_cols).astype(np.int32)
    cell_count = int(hm_rows.size)
    centroid_rc = (int(round(float(hm_rows.mean()))), int(round(float(hm_cols.mean()))))
    bbox = (
        int(hm_rows.min()),
        int(hm_cols.min()),
        int(hm_rows.max()),
        int(hm_cols.max()),
    )

    if existing_fid is None:

        fid = _next_detected_id(graph)
        base_node.id = fid
        base_node.track_id = track_id
        base_node.provenance = "detected"
        base_node.centroid = centroid_rc
        base_node.bbox = bbox
        base_node.cell_count = cell_count
        base_node.confidence = float(confidence)
        base_node.observation_count = 1
        base_node.first_seen_t = now
        base_node.last_seen_t = now
        if evidence_id is not None and evidence_id not in base_node.evidence_refs:
            base_node.evidence_refs.append(evidence_id)
        if updated_belief is not None:
            base_node.mask_belief = updated_belief.to_sparse_serializable()
        if voxel_z_range is not None:
            base_node.voxel_z_range = (
                float(voxel_z_range[0]),
                float(voxel_z_range[1]),
            )

        graph.nodes[fid] = base_node
        if graph.objects_by_class:
            graph.objects_by_class.setdefault(base_node.class_name, {})[fid] = base_node

        # Snapshot the pre-insert stacks, extend the cache, and run the
        # shared edge-build for this one new row against the existing
        # graph.
        cache.add(
            fid,
            det_cells,
            centroid=(float(centroid_rc[0]), float(centroid_rc[1])),
            cell_count=cell_count,
        )
        new_idx = cache._fid_to_idx[fid]
        columns = sparse_edges_for_rows(
            index=cache._cell_index,
            rows=np.array([new_idx]),
            centroids=cache.centroids,
            cell_counts=cache.cell_counts,
            cell_size_m=float(graph.cell_size_m),
        )
        _apply_edge_columns(graph, cache, columns)
        _append_edge_columns_cache(graph, columns)
        graph.edges.setdefault(fid, [])
        return fid

    # Repeat sighting: update the existing node in place.
    node = graph.nodes[existing_fid]
    # Adopt the current frame's track_id and projected cells so
    # subsequent exact-track lookups and mask-IoU re-ID see fresh
    # state. SAM 3.1 video churns its integer ids; the IoU fallback in
    # :func:`_find_track` got us here, and pinning the latest id keeps
    # the next frame's exact-match fast path live.
    node.track_id = track_id
    if getattr(base_node, "cells", None) is not None:
        node.cells = base_node.cells
    node.centroid = centroid_rc
    node.bbox = bbox
    node.cell_count = cell_count
    node.observation_count += 1
    n_obs = node.observation_count
    node.confidence = (
        (node.confidence * (n_obs - 1) + float(confidence)) / n_obs
        if n_obs > 0
        else float(confidence)
    )
    node.last_seen_t = now
    if evidence_id is not None and evidence_id not in node.evidence_refs:
        node.evidence_refs.append(evidence_id)
    if updated_belief is not None:
        node.mask_belief = updated_belief.to_sparse_serializable()
    if voxel_z_range is not None:
        node.voxel_z_range = (
            float(voxel_z_range[0]),
            float(voxel_z_range[1]),
        )

    cache.replace(
        existing_fid,
        det_cells,
        centroid=(float(centroid_rc[0]), float(centroid_rc[1])),
        cell_count=cell_count,
    )

    # Rebuild this row's edges: purge existing, then re-emit against its
    # grid neighbourhood. ``sparse_edges_for_rows`` works in cache row
    # space and skips the row itself, so there is no synthetic index
    # space to remap back.
    _purge_edges_for_fid(graph, cache, existing_fid)
    columns = sparse_edges_for_rows(
        index=cache._cell_index,
        rows=np.array([cache._fid_to_idx[existing_fid]]),
        centroids=cache.centroids,
        cell_counts=cache.cell_counts,
        cell_size_m=float(graph.cell_size_m),
    )
    if columns["src"].size > 0:
        _apply_edge_columns(graph, cache, columns)
        _append_edge_columns_cache(graph, columns)
    return existing_fid


# Production match thresholds for the 3D voxel coverage matcher. Two
# rules OR'd together; a candidate is a match if either fires.
#   inside rule: most of what SAM saw is inside this candidate;
#                handles partial-side observations of one object.
#   covers rule: this SAM mask covers most of the candidate;
#                handles a wide SAM mask spanning several small prebakes
#                  (row-of-townhomes case).
# The 3D rules carry no minimum-fraction floor on inside_rule: class
# compat plus the z gap gate already reject the "tiny SAM blob inside a
# giant building" false-attribution case a floor would guard against.
FRAC_IN_PREBAKE_MIN = 0.5  # inside rule (inter / |sam_voxels|)
FRAC_OF_PREBAKE_MIN_COVERS = 0.5  # covers rule (inter / |prebake_voxels|)
Z_GAP_MAX_M = (
    2.0  # SAM and candidate z ranges must overlap or be within this many meters
)
# 2.0 m absorbs depth-noise jitter at building bases and SAM mask boundary
# wobble that pushes voxels a meter or two outside the prebake's labelled
# z range. 1.0 m was too strict; a low-altitude oblique view of a
# building facade was getting rejected.



def _rules_match(frac_in_pb: float, frac_of_pb: float) -> bool:
    """Combined match predicate. Returns True when either rule fires."""
    inside_rule = frac_in_pb >= FRAC_IN_PREBAKE_MIN
    covers_rule = frac_of_pb >= FRAC_OF_PREBAKE_MIN_COVERS
    return inside_rule or covers_rule


def _z_overlap_m(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Signed z-range overlap in metres.

    Positive when the two ranges overlap (intersection length); negative
    when they are disjoint (negation of the gap between them). Useful as
    an auditable per-candidate field on the matcher's top-3 output so a
    follow-up calibration pass can fit the z-gap gate from data.
    """
    lo = max(float(a[0]), float(b[0]))
    hi = min(float(a[1]), float(b[1]))
    if hi >= lo:
        return float(hi - lo)
    return float(hi - lo)


def _node_voxels(node: MapObject) -> np.ndarray:
    """Extract the ``(N, 3) int32`` accumulated voxel set from a node's
    3D mask_belief, or ``(0, 3)`` if the node has no belief yet."""
    if node.mask_belief is None:
        return np.empty((0, 3), dtype=np.int32)
    raw_voxels, _values = node.mask_belief
    if not raw_voxels:
        return np.empty((0, 3), dtype=np.int32)
    return np.asarray(raw_voxels, dtype=np.int32).reshape(-1, 3)


def _get_classmap(graph: ObjectGraph) -> dict | None:
    """Return the per-class heightmap installed on the graph by the
    CityNav bootstrap (``search_loop.py`` calls ``load_classmap`` once per
    episode and stashes it as ``graph.__dict__['_classmap']``). Returns
    ``None`` when no classmap is attached, which routes callers to the
    2D match path."""
    return graph.__dict__.get("_classmap")


def _find_track_3d(
    graph: ObjectGraph,
    track_id: str,
    *,
    voxel_set: np.ndarray,
    voxel_z_range: tuple[float, float],
    sam_label: str | None,
    z_gap_max_m: float = Z_GAP_MAX_M,
) -> tuple[str | None, dict]:
    """Locate the detected node for ``track_id`` via 3D voxel coverage.

    Primary: exact ``track_id`` match. Fallback: dual-rule asymmetric 3D
    coverage (:func:`_rules_match`) against every detected node of a
    compatible class, with the z gap gate. Returns ``(fid, info)`` where
    ``info`` is a debug dict carrying the match score, intersection count,
    and the best near-miss candidate so callers can stamp a dedup record.
    """
    info: dict = {"match_score": 0.0, "best_near_miss": None, "candidates": []}
    for fid, node in graph.nodes.items():
        if node.provenance != "detected":
            continue
        if node.track_id == track_id:
            info["match_score"] = 1.0
            info["primary"] = "track_id"
            return fid, info
    if voxel_set.shape[0] == 0:
        return None, info
    best_inter = -1
    best_frac_in = 0.0
    best_frac_of = 0.0
    best_fid: str | None = None
    best_node_voxels: np.ndarray = np.empty((0, 3), dtype=np.int32)
    near_inter = 0
    near_frac_in = 0.0
    near_fid: str | None = None
    for fid, node in graph.nodes.items():
        if node.provenance != "detected":
            continue
        cand_voxels = _node_voxels(node)
        if cand_voxels.shape[0] == 0:
            continue
        cand_z = _voxel_set_z_range(cand_voxels)
        if not z_ranges_compatible(voxel_z_range, cand_z, gap_max_m=z_gap_max_m):
            continue
        inter, frac_in, frac_of = coverage_metrics(voxel_set, cand_voxels)
        if inter == 0:
            continue
        info["candidates"].append(
            {
                "fid": fid,
                "inter": inter,
                "frac_in_sam": float(frac_in),
                "frac_of_cand": float(frac_of),
            }
        )
        if _rules_match(frac_in, frac_of) and inter > best_inter:
            best_inter = inter
            best_frac_in = frac_in
            best_frac_of = frac_of
            best_fid = fid
            best_node_voxels = cand_voxels
        elif inter > near_inter:
            near_inter = inter
            near_frac_in = frac_in
            near_fid = fid
    if best_fid is not None:
        info["match_score"] = float(best_frac_in)
        info["primary"] = "voxel_coverage"
        info["inter"] = int(best_inter)
        info["frac_in_sam"] = float(best_frac_in)
        info["frac_of_cand"] = float(best_frac_of)
        info["candidate_voxel_count"] = int(best_node_voxels.shape[0])
        return best_fid, info
    if near_fid is not None:
        info["best_near_miss"] = {
            "fid": near_fid,
            "inter": int(near_inter),
            "frac_in_sam": float(near_frac_in),
            "reason": "neither inside_rule nor covers_rule fired",
        }
    return None, info


def _find_track(
    graph: ObjectGraph,
    track_id: str,
    *,
    cells: np.ndarray | None = None,
    class_name: str | None = None,
    iou_threshold: float = 0.3,
) -> str | None:
    """Locate the detected node for ``track_id``.

    Primary: exact ``track_id`` match. Fallback: mask IoU within
    ``class_name`` bucket when ``cells`` is provided. SAM 3.1 video's
    integer track ids churn every few frames, so the raw id is only a
    frame-local hint; the cross-frame re-identification signal is
    mask-cell overlap (an AABB swallows thin diagonals like roads and
    folds unrelated detections together). Returns ``None`` when no
    candidate clears the IoU threshold either.
    """
    for fid, node in graph.nodes.items():
        if node.provenance != "detected":
            continue
        if node.track_id == track_id:
            return fid
    if cells is None:
        return None
    cache = get_mask_cache(graph)
    if cache is None or len(cache) == 0:
        return None
    cells_arr = np.asarray(cells, dtype=np.int64).reshape(-1, 2)
    valid = (
        (cells_arr[:, 0] >= 0)
        & (cells_arr[:, 0] < cache.H)
        & (cells_arr[:, 1] >= 0)
        & (cells_arr[:, 1] < cache.W)
    )
    if not np.any(valid):
        return None
    det_cells = np.unique(
        (cells_arr[valid, 0] * cache.W + cells_arr[valid, 1]).astype(np.int32)
    )
    all_iou = cache.iou_against_cells(det_cells)
    best_fid: str | None = None
    best_iou = float(iou_threshold)
    for fid, node in graph.nodes.items():
        if node.provenance != "detected":
            continue
        if class_name is not None and node.class_name != class_name:
            continue
        idx = cache._fid_to_idx.get(fid)
        if idx is None:
            continue
        iou = float(all_iou[idx])
        if iou >= best_iou:
            best_iou = iou
            best_fid = fid
    return best_fid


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
    ``grid_mask``, ``cells``, ``confidence``, ``frame_idx``, ``now``,
    ``evidence_id``). First-sight tracks (no existing fid) fall through to
    the single-path code; they need per-track edge emission anyway and
    the edge cost is K=1 regardless. Repeat-sight tracks share one
    batched ``sparse_edges_for_rows`` call over all replaced rows, which
    emits each pair once even when both of its ends were replaced.

    Returns the node ids in input order (one per replace).

    Produces the same final edge set as looping
    :func:`upsert_tracked_detected` sequentially; the batched path runs
    all cache replaces + purges first, then computes all edges against
    the fully-updated cache, matching the sequential code's final state
    (each single call purges prior-track edges and recomputes with the
    latest masks).
    """
    if not replaces:
        return []
    # The batched path mutates centroids on every repeat replace and inserts
    # new nodes via the fresh-call fall-through; either invalidates the
    # cached centroid kd-tree.
    graph.invalidate_proximity_index()

    cache = _ensure_mask_cache(graph, grid_shape=grid_shape)
    H, W = cache.grid_shape

    # First pass: split into fresh vs repeat. Fresh tracks take the
    # single-call path (K=1 is already optimal for a new insertion;
    # batching would mean emitting new-vs-new edges that the sequential
    # loop doesn't, breaking parity with the bake).
    #
    # Capture the ``_find_track`` result on the replace dict here so the
    # second pass can reuse it without re-querying. The fresh-call pass
    # below mutates the graph (adds nodes, updates track_id /
    # world_bbox on existing rows), which can invalidate a subsequent
    # ``_find_track`` lookup that returned non-None in this pass; so a
    # second-pass lookup is not guaranteed to reproduce the first-pass
    # split, and we must not re-query.
    repeat_calls: list[dict] = []
    fresh_calls: list[dict] = []
    for r in replaces:
        voxel_set = r.get("voxel_set")
        voxel_z_range = r.get("voxel_z_range")
        sam_label = r.get("sam_label")
        if (
            voxel_set is not None
            and voxel_set.shape[0] > 0
            and voxel_z_range is not None
        ):
            existing, track_info = _find_track_3d(
                graph,
                r["track_id"],
                voxel_set=voxel_set,
                voxel_z_range=voxel_z_range,
                sam_label=sam_label,
            )
            r["_track_info"] = track_info
        else:
            existing = _find_track(
                graph,
                r["track_id"],
                cells=getattr(r["base_node"], "cells", None),
                class_name=r["base_node"].class_name,
            )
        r["_existing_fid"] = existing
        if existing is None:
            fresh_calls.append(r)
        else:
            repeat_calls.append(r)

    results: dict[int, str] = {}

    for idx, r in enumerate(replaces):
        if r in fresh_calls:
            fid = upsert_tracked_detected(
                graph,
                track_id=r["track_id"],
                base_node=r["base_node"],
                grid_mask=r["grid_mask"],
                cells=r["cells"],
                confidence=r["confidence"],
                frame_idx=r["frame_idx"],
                now=r.get("now"),
                evidence_id=r.get("evidence_id"),
                grid_shape=grid_shape,
                shrink_on_miss=shrink_on_miss,
                voxel_set=r.get("voxel_set"),
                voxel_z_range=r.get("voxel_z_range"),
                sam_label=r.get("sam_label"),
            )
            results[idx] = fid

    if not repeat_calls:
        return [results[i] for i in range(len(replaces))]

    # Second pass: for every repeat, update node attrs + cache row + mask
    # belief in place. Collect the replaced row indices so we can drive a
    # single batched edge recompute below.
    replaced_indices: list[int] = []
    replaced_fids: list[str] = []
    # Index repeats back to their position in the original ``replaces``
    # list so the fresh-fallback path can write into ``results``.
    repeat_idx_lookup = {
        id(r): idx for idx, r in enumerate(replaces) if r in repeat_calls
    }
    surviving_repeats: list[dict] = []
    for r in repeat_calls:
        existing_fid = r.get("_existing_fid")
        # Defensive fallback: the fresh-call pass above can mutate the
        # graph in ways that invalidate a Pass-1 ``_find_track`` match
        # (a new node may have stolen the track_id; an existing node's
        # world_bbox may have shifted below the IoU threshold). When
        # that happens, route this replace through the single-call
        # fresh path so the upsert still succeeds rather than asserting.
        if existing_fid is None or existing_fid not in graph.nodes:
            fid = upsert_tracked_detected(
                graph,
                track_id=r["track_id"],
                base_node=r["base_node"],
                grid_mask=r["grid_mask"],
                cells=r["cells"],
                confidence=r["confidence"],
                frame_idx=r["frame_idx"],
                now=r.get("now"),
                evidence_id=r.get("evidence_id"),
                grid_shape=grid_shape,
                shrink_on_miss=shrink_on_miss,
                voxel_set=r.get("voxel_set"),
                voxel_z_range=r.get("voxel_z_range"),
                sam_label=r.get("sam_label"),
            )
            results[repeat_idx_lookup[id(r)]] = fid
            continue
        surviving_repeats.append(r)
        node = graph.nodes[existing_fid]
        # Adopt the current frame's track_id + projected cells; the
        # mask-IoU fallback match may have landed us here under a
        # churned SAM id.
        node.track_id = r["track_id"]
        rb = r["base_node"]
        if getattr(rb, "cells", None) is not None:
            node.cells = rb.cells

        grid_mask = r["grid_mask"]
        if grid_mask.shape != (H, W):
            raise ValueError(
                f"grid_mask shape {grid_mask.shape} != cache grid {(H, W)}"
            )
        confidence = float(r["confidence"])
        now_val = r.get("now")
        now_val = now_val if now_val is not None else time.time()

        voxel_set = r.get("voxel_set")
        voxel_z_range = r.get("voxel_z_range")
        sam_label = r.get("sam_label")
        classmap = _get_classmap(graph)
        fine_grid_shape = _fine_grid_shape(cache, classmap)
        updated_belief: MaskBelief | None = None
        if (
            voxel_set is not None
            and voxel_set.shape[0] > 0
            and voxel_z_range is not None
        ):
            prior_belief: MaskBelief | None = None
            if node.mask_belief is not None:
                prior_belief = MaskBelief.from_sparse_serializable(
                    node.mask_belief, fine_grid_shape
                )
            updated_belief = update_mask_belief(
                prior_belief,
                voxel_set,
                confidence=confidence,
                grid_shape=fine_grid_shape,
                shrink_on_miss=shrink_on_miss,
            )
        hard_mask = np.asarray(grid_mask, dtype=bool)
        hm_rows, hm_cols = np.where(hard_mask)
        if hm_rows.size == 0:
            continue

        # Row-major np.where output is already the cache's flat-cell-id
        # order; reuse it instead of handing over a grid to rescan.
        det_cells = (hm_rows * cache.W + hm_cols).astype(np.int32)
        cell_count = int(hm_rows.size)
        centroid_rc = (
            int(round(float(hm_rows.mean()))),
            int(round(float(hm_cols.mean()))),
        )
        bbox = (
            int(hm_rows.min()),
            int(hm_cols.min()),
            int(hm_rows.max()),
            int(hm_cols.max()),
        )

        node.centroid = centroid_rc
        node.bbox = bbox
        node.cell_count = cell_count
        node.observation_count += 1
        n_obs = node.observation_count
        node.confidence = (
            (node.confidence * (n_obs - 1) + confidence) / n_obs
            if n_obs > 0
            else confidence
        )
        node.last_seen_t = now_val
        evidence_id = r.get("evidence_id")
        if evidence_id is not None and evidence_id not in node.evidence_refs:
            node.evidence_refs.append(evidence_id)
        if updated_belief is not None:
            node.mask_belief = updated_belief.to_sparse_serializable()
        if voxel_z_range is not None:
            node.voxel_z_range = (
                float(voxel_z_range[0]),
                float(voxel_z_range[1]),
            )

        cache.replace(
            existing_fid,
            det_cells,
            centroid=(float(centroid_rc[0]), float(centroid_rc[1])),
            cell_count=cell_count,
        )

        replaced_indices.append(cache._fid_to_idx[existing_fid])
        replaced_fids.append(existing_fid)

    # One batched purge over all replaced fids; avoids the per-track
    # linear scan of graph.edges that dominated the profile before B6.
    _purge_edges_for_fids_batch(graph, cache, replaced_fids)

    if not replaced_indices:
        # All repeats had empty masks after belief update; still record
        # fids for the caller.
        for idx, r in enumerate(replaces):
            if r in repeat_calls:
                fid = _find_track(graph, r["track_id"]) or ""
                results[idx] = fid
        return [results[i] for i in range(len(replaces))]

    # One batched edge recompute across all replaced rows. Each replaced
    # row is scored against its own neighbourhood, and pairs where both
    # ends are replaced are emitted once, so no exclusion set or
    # synthetic index space is needed.
    columns = sparse_edges_for_rows(
        index=cache._cell_index,
        rows=np.array(replaced_indices, dtype=np.int32),
        centroids=cache.centroids,
        cell_counts=cache.cell_counts,
        cell_size_m=float(graph.cell_size_m),
    )
    if columns["src"].size > 0:
        _apply_edge_columns(graph, cache, columns)
        _append_edge_columns_cache(graph, columns)

    # Record the repeat fids back into results at their original indices.
    repeat_iter = iter(replaced_fids)
    for idx, r in enumerate(replaces):
        if r in repeat_calls and idx not in results:
            results[idx] = next(repeat_iter, "")
    return [results.get(i, "") for i in range(len(replaces))]
