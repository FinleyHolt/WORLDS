"""Match: which runtime node, if any, a detection re-observes.

Paper §III-B, "Updates from perception": repeated detections of the same
object across stops, matched by class and position, are merged into a single
runtime node; unmatched detections instantiate new nodes; detections are
never merged into prior features. This module is the matching step of every
upsert in :mod:`worlds.sws.graph.runtime`. Every matcher here considers only
``provenance="detected"`` nodes, so a detection never folds into a prior
node (``tests/sws/test_no_detection_folds_into_a_prior.py``).

"Class" is a node's ``class_name``: for a detection, the graph category
:func:`~worlds.perception.class_hint.resolve_class_hint` files its label under.
Prior nodes are never candidates, so only that vocabulary is compared, and
:func:`same_class` is the one rule every matcher applies.

A *tracked* detection (one with a footprint on the tile's cells, which the
world-space tracker stamped with a stable ``track_id`` and which carries
its voxel set) is matched by :func:`_find_track_3d`: the exact track id,
then 3D voxel coverage of a runtime node of its class. A geolocated
detection that covers none of the tile's cells (a live frame reaching past
the tile's edge) is matched by :func:`match_detection`: mask IoU within
the class, else the nearest same-class centroid inside the dedup radius.
"""

from __future__ import annotations

import numpy as np

from worlds.sws.graph.voxels import (
    voxel_z_range as _voxel_set_z_range,
    voxels_to_keys,
    z_ranges_compatible,
)
from worlds.sws.graph.mask_cache import MaskCache, cells_from_source
from worlds.sws.graph.model import MapObject, ObjectGraph


def same_class(node: MapObject, class_name: str) -> bool:
    """Whether a detection of ``class_name`` may merge into runtime node
    ``node``: both carry the same graph category, so a car never merges into
    the lot it is parked on."""
    return node.class_name == class_name


# ---------------------------------------------------------------------------
# Untracked detections: by class and position
# ---------------------------------------------------------------------------


def _cells_for_detected_node(node: MapObject, H: int, W: int) -> np.ndarray:
    """Sorted flat cell ids for ``node.cells``, or its bbox fallback.

    Detected nodes that arrive with the perception adapter's
    ``tile_cells`` populated give a tight footprint; nodes carrying only
    a bbox give the filled rectangle (conservative). A cell list whose
    entries all fall outside the grid falls through to the bbox.
    """
    cells = node.cells
    if cells is not None:
        cells_arr = np.asarray(cells, dtype=np.int64).reshape(-1, 2)
        if cells_arr.size:
            rs = cells_arr[:, 0]
            cs = cells_arr[:, 1]
            valid = (rs >= 0) & (rs < H) & (cs >= 0) & (cs < W)
            if np.any(valid):
                return np.unique((rs[valid] * W + cs[valid]).astype(np.int32))
    return cells_from_source(None, node.bbox, (H, W))


def match_detection(
    graph: ObjectGraph,
    node: MapObject,
    *,
    dedup_radius_m: float,
    iou_threshold: float,
    cache: MaskCache,
) -> str | None:
    """The runtime node of ``node``'s class an untracked detection
    re-observes, or ``None``.

    Mask IoU first, for a detection that carries a footprint: it is the
    cross-frame re-identification signal, since a partial mask can drift its
    centroid past ``dedup_radius_m`` while its cells still overlap the
    earlier observation's, and the class rule keeps a car whose mask
    overlaps a building from matching it; of the nodes at ``iou_threshold``
    or more, the last at the highest IoU. Otherwise the nearest same-class
    centroid strictly within ``dedup_radius_m`` (the earliest node on a
    tie).
    """
    candidates = [
        fid for fid, n in graph.nodes.items()
        if n.provenance == "detected" and same_class(n, node.class_name)
    ]
    if not candidates:
        return None
    if node.cells is not None or node.cell_count > 1:
        iou = cache.iou_against_cells(_cells_for_detected_node(node, cache.H, cache.W))
        best_fid: str | None = None
        best_iou = float(iou_threshold)
        for fid in candidates:
            idx = cache._fid_to_idx.get(fid)
            if idx is not None and float(iou[idx]) >= best_iou:
                best_iou, best_fid = float(iou[idx]), fid
        if best_fid is not None:
            return best_fid
    cents = np.asarray([graph.nodes[fid].centroid for fid in candidates], dtype=np.float64)
    d = np.hypot(cents[:, 0] - float(node.centroid[0]), cents[:, 1] - float(node.centroid[1]))
    nearest = int(np.argmin(d))
    return candidates[nearest] if d[nearest] < float(dedup_radius_m) / float(graph.cell_size_m) else None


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
FRAC_IN_PREBAKE_MIN = 0.5  # inside rule (inter / |sam_voxels|)
FRAC_OF_PREBAKE_MIN_COVERS = 0.5  # covers rule (inter / |prebake_voxels|)
Z_GAP_MAX_M = (
    2.0  # SAM and candidate z ranges must overlap or be within this many meters
)
# 2.0 m absorbs depth-noise jitter at building bases and SAM mask boundary
# wobble, which push voxels a metre or two outside an object's z range.


def _rules_match(frac_in_pb: float, frac_of_pb: float) -> bool:
    """Combined match predicate. Returns True when either rule fires."""
    inside_rule = frac_in_pb >= FRAC_IN_PREBAKE_MIN
    covers_rule = frac_of_pb >= FRAC_OF_PREBAKE_MIN_COVERS
    return inside_rule or covers_rule


def _voxel_keys(graph: ObjectGraph, fid: str, node: MapObject) -> tuple[int, tuple[float, float], np.ndarray] | None:
    """A node's voxel count, voxel z range and sorted unique voxel keys, or
    ``None`` when it has no voxels.

    Computed once per voxel set and kept on the graph: an update replaces a
    node's ``voxels``, never mutates them, so the entry holds until the
    array it was read from is replaced. Every match at a stop reads every
    candidate, so this keeps a stop's matching linear in the nodes.
    """
    voxels = node.voxels
    if voxels is None or voxels.shape[0] == 0:
        return None
    by_fid = graph.__dict__.setdefault("_voxel_keys", {})
    hit = by_fid.get(fid)
    if hit is not None and hit[0] is voxels:
        return hit[1]
    entry = (int(voxels.shape[0]), _voxel_set_z_range(voxels), np.unique(voxels_to_keys(voxels)))
    by_fid[fid] = (voxels, entry)
    return entry


def _find_track_3d(
    graph: ObjectGraph,
    track_id: str,
    *,
    class_name: str,
    voxel_set: np.ndarray,
    voxel_z_range: tuple[float, float],
) -> str | None:
    """Locate the detected node for ``track_id`` via 3D voxel coverage.

    Primary: exact ``track_id`` match. Fallback: dual-rule asymmetric 3D
    coverage (:func:`_rules_match`) against every detected node of
    ``class_name`` (:func:`same_class`) that passes the z gap gate; of the
    nodes a rule fires on, the one sharing the most voxels. ``None`` when
    neither finds a node. The coverage fractions divide the shared voxels by
    the detection's voxel count (inside rule) and the node's (covers rule).
    """
    for fid, node in graph.nodes.items():
        if node.provenance == "detected" and node.track_id == track_id:
            return fid
    if voxel_set.shape[0] == 0:
        return None
    n_sam = float(voxel_set.shape[0])
    sam_keys = np.unique(voxels_to_keys(voxel_set))
    best_inter = -1
    best_fid: str | None = None
    for fid, node in graph.nodes.items():
        if node.provenance != "detected" or not same_class(node, class_name):
            continue
        cand = _voxel_keys(graph, fid, node)
        if cand is None:
            continue
        n_cand, cand_z, cand_keys = cand
        if not z_ranges_compatible(voxel_z_range, cand_z, gap_max_m=Z_GAP_MAX_M):
            continue
        inter = int(np.intersect1d(sam_keys, cand_keys, assume_unique=True).size)
        if _rules_match(inter / n_sam, inter / n_cand) and inter > best_inter:
            best_inter = inter
            best_fid = fid
    return best_fid


def find_existing_track(graph: ObjectGraph, replace: dict) -> str | None:
    """The runtime node a tracked detection re-observes, or ``None``:
    :func:`_find_track_3d` over ``replace``, one of
    :func:`~worlds.sws.graph.runtime.upsert_tracked_detected_batch`'s
    records."""
    return _find_track_3d(
        graph,
        replace["track_id"],
        class_name=replace["base_node"].class_name,
        voxel_set=replace["voxel_set"],
        voxel_z_range=replace["voxel_z_range"],
    )
