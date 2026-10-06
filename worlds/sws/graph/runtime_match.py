"""Match: which runtime node, if any, a detection re-observes.

Paper §III-B, "Updates from perception": repeated detections of the same
object across stops, matched by class and position, are merged into a single
runtime node; unmatched detections instantiate new nodes; detections are
never merged into prior features. This module is the matching step of every
upsert in :mod:`worlds.sws.graph.runtime`. Every matcher here considers only
``provenance="detected"`` nodes, so a detection never folds into a prior
node (``tests/sws/test_no_detection_folds_into_a_prior.py``).

"Class" is a node's ``class_name``: for a detection, the class bucket
:func:`~worlds.perception.class_hint.resolve_class_hint` gives its label.
Prior nodes are never candidates, so only that vocabulary is compared, and
:func:`same_class` is the one rule every matcher applies.

A *tracked* detection (one the world-space tracker stamped with a stable
``track_id``) is matched by :func:`_find_track_3d` when it carries a voxel
set (the exact track id, then 3D voxel coverage of a runtime node of its
class), else by :func:`_find_track`: the exact track id first, then
footprint overlap within its class. An *untracked* batch is matched by
:class:`DedupClassBucket`: mask IoU within the class, else the nearest
same-class centroid inside the dedup radius, earlier members of the same
batch included.
"""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np

from worlds.sws.graph.classmap import (
    coverage_metrics,
    voxel_z_range as _voxel_set_z_range,
    z_ranges_compatible,
)
from worlds.sws.graph.mask_cache import cells_from_source, get_mask_cache
from worlds.sws.graph.model import MapObject, ObjectGraph


def same_class(node: MapObject, class_name: str) -> bool:
    """Whether a detection of ``class_name`` may merge into runtime node
    ``node``: both carry the same class bucket, so a car never merges into
    the lot it is parked on."""
    return node.class_name == class_name


# ---------------------------------------------------------------------------
# Untracked detections: one frame's batch, by class and position
# ---------------------------------------------------------------------------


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


class DedupClassBucket:
    """Class-bucketed snapshot of detected centroids for batched dedup.

    A bucket holds the nodes of one ``class_name``, so every lookup in it is
    :func:`same_class`'s rule. Per class, the centroids of detected nodes already present at
    construction (the *static* bucket) live in a precomputed
    :class:`scipy.spatial.cKDTree`, so per-new-node lookup is one
    O(log N) tree query instead of an O(N) ``np.linalg.norm`` scan.
    Within-batch siblings are matched by :meth:`prepare_within_batch`
    (earliest sibling wins on a tie), and every insert joins its class's
    mask-IoU bucket through :meth:`add`.
    """

    def __init__(self, graph: ObjectGraph) -> None:
        self._cell_size_m: float = float(graph.cell_size_m)
        # Static bucket (filled once at __init__).
        self._static_fids: dict[str, list[str]] = {}
        self._static_trees: dict[str, Any] = {}
        # Class-bucketed detected-fid list for mask-IoU re-identification.
        # ``match_by_iou`` rasterises the new node's cells into a flat
        # mask and asks the MaskCache for IoU against every cached row;
        # this bucket scopes the lookup to within-class candidates so an
        # incompatible-class overlap doesn't get folded.
        self._class_to_detected_fids: dict[str, list[str]] = {}
        # Pre-batched static-side match cache, populated by
        # :meth:`prepare_static`. Keyed by ``id(node)`` so the upsert
        # loop's static-side match is a dict lookup instead of a tree
        # query. ``(fid_or_None, d_cells_or_inf)``.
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
            self._static_trees[cls] = (
                _cKDTree(arr) if _cKDTree is not None and arr.size else None
            )

    def prepare_static(
        self, nodes: Iterable[MapObject], *, dedup_radius_m: float
    ) -> None:
        """Pre-compute static-bucket nearest-neighbour matches for every
        node in one batched ``cKDTree.query`` per class.

        Called once per upsert before the per-node loop so that its
        static-side match (:meth:`static_match`) is a dict lookup.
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

    def static_match(self, node: MapObject) -> tuple[str | None, float]:
        """The nearest detected node of ``node``'s class present before the
        batch, within the dedup radius, and its distance in cells:
        ``(None, inf)`` when none is (:meth:`prepare_static` filled it)."""
        cached = self._static_match_cache.get(id(node))
        if cached is None:
            return None, float("inf")
        return cached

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
        """Bookkeeping for the IoU re-identification path. Within-batch
        centroid dedup is pre-baked at the start of the upsert via
        :meth:`prepare_within_batch`, so no per-class fresh-centroid list
        is kept; one would make each match O(N_fresh) and dominate the
        'building' fold."""
        self._class_to_detected_fids.setdefault(node.class_name, []).append(fid)


def match_detection(
    dedup: DedupClassBucket,
    node: MapObject,
    *,
    batch_idx: int,
    within_batch: dict[int, tuple[int, float]],
    resolved_ids: list[str],
    iou_threshold: float,
    cache,
) -> str | None:
    """The runtime node an untracked detection re-observes, or ``None``.

    Mask IoU first, for a detection that carries a footprint: it is the
    cross-frame re-identification signal, since a partial or oblique mask
    can drift its centroid past ``dedup_radius_m`` while its cells still
    overlap the earlier observation's, and the class buckets keep a car
    whose mask overlaps a building from matching it. Otherwise the nearest
    same-class centroid within the radius, among the nodes present before
    the batch and this batch's earlier members (``resolved_ids`` holds the
    fid each of them resolved to), whichever is closer.
    """
    if node.cells is not None or node.cell_count > 1:
        matched = dedup.match_by_iou(node, iou_threshold=iou_threshold, cache=cache)
        if matched is not None:
            return matched
    static_fid, static_d = dedup.static_match(node)
    wb = within_batch.get(batch_idx)
    if wb is not None:
        j_idx, j_d = wb
        if j_d < static_d:
            # Earlier sibling is closer; use its fid (already
            # allocated since j_idx < batch_idx).
            return resolved_ids[j_idx]
    return static_fid


# ---------------------------------------------------------------------------
# Tracked detections: by track id, then by footprint
# ---------------------------------------------------------------------------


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


def _node_voxels(node: MapObject) -> np.ndarray:
    """Extract the ``(N, 3) int32`` accumulated voxel set from a node's
    3D mask_belief, or ``(0, 3)`` if the node has no belief yet."""
    if node.mask_belief is None:
        return np.empty((0, 3), dtype=np.int32)
    raw_voxels, _values = node.mask_belief
    if not raw_voxels:
        return np.empty((0, 3), dtype=np.int32)
    return np.asarray(raw_voxels, dtype=np.int32).reshape(-1, 3)


def _find_track_3d(
    graph: ObjectGraph,
    track_id: str,
    *,
    class_name: str,
    voxel_set: np.ndarray,
    voxel_z_range: tuple[float, float],
    z_gap_max_m: float = Z_GAP_MAX_M,
) -> tuple[str | None, dict]:
    """Locate the detected node for ``track_id`` via 3D voxel coverage.

    Primary: exact ``track_id`` match. Fallback: dual-rule asymmetric 3D
    coverage (:func:`_rules_match`) against every detected node of
    ``class_name`` (:func:`same_class`), with the z gap gate. Returns
    ``(fid, info)`` where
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
        if node.provenance != "detected" or not same_class(node, class_name):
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
        if class_name is not None and not same_class(node, class_name):
            continue
        idx = cache._fid_to_idx.get(fid)
        if idx is None:
            continue
        iou = float(all_iou[idx])
        if iou >= best_iou:
            best_iou = iou
            best_fid = fid
    return best_fid


def find_existing_track(graph: ObjectGraph, replace: dict) -> str | None:
    """The runtime node a tracked detection re-observes, or ``None``.

    ``replace`` holds :func:`~worlds.sws.graph.runtime.upsert_tracked_detected`'s
    arguments. A detection with a voxel set is matched in 3D
    (:func:`_find_track_3d`, by track id then voxel coverage within its
    class, whose debug record is stamped on ``replace`` as ``_track_info``);
    one without, by track id then footprint IoU within its class
    (:func:`_find_track`).
    """
    voxel_set = replace.get("voxel_set")
    voxel_z_range = replace.get("voxel_z_range")
    if has_voxels(voxel_set, voxel_z_range):
        existing, track_info = _find_track_3d(
            graph,
            replace["track_id"],
            class_name=replace["base_node"].class_name,
            voxel_set=voxel_set,
            voxel_z_range=voxel_z_range,
        )
        replace["_track_info"] = track_info
        return existing
    return _find_track(
        graph,
        replace["track_id"],
        cells=getattr(replace["base_node"], "cells", None),
        class_name=replace["base_node"].class_name,
    )


def has_voxels(voxel_set: np.ndarray | None, voxel_z_range: tuple[float, float] | None) -> bool:
    """Whether a detection carries the 3D evidence the voxel matcher and
    the mask belief read: a non-empty voxel set and its z range."""
    return voxel_set is not None and voxel_set.shape[0] > 0 and voxel_z_range is not None
