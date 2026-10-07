"""Match: which runtime node, if any, a detection re-observes.

Paper §III-B, "Updates from perception": repeated detections of one object,
matched by class and position, merge into a single runtime node; unmatched
detections become new nodes; detections never merge into prior features
(every matcher here considers only ``provenance="detected"`` nodes).

A *tracked* detection (on the tile's cells, with a ``track_id`` and voxels)
is matched by :func:`_find_track_3d`: exact track id, then 3D voxel coverage.
A detection on none of the tile's cells (a live frame past the tile's edge)
is matched by :func:`match_detection`: nearest same-class centroid within 3 m.
"""

from __future__ import annotations

import numpy as np

from worlds.sws.graph.voxels import (
    voxel_z_range as _voxel_set_z_range,
    voxels_to_keys,
    z_ranges_compatible,
)
from worlds.sws.graph.model import MapObject, ObjectGraph


def same_class(node: MapObject, class_name: str) -> bool:
    """Whether a detection of ``class_name`` may merge into ``node``: same
    graph category (from ``class_hint.resolve_class_hint``)."""
    return node.class_name == class_name


# ---------------------------------------------------------------------------
# Untracked detections: by class and position
# ---------------------------------------------------------------------------


#: An untracked detection merges into a same-class detected node whose
#: centroid lies strictly within this radius.
DEDUP_RADIUS_M = 3.0


def match_detection(graph: ObjectGraph, node: MapObject) -> str | None:
    """The runtime node of ``node``'s class an untracked detection
    re-observes, or ``None``: the nearest same-class centroid strictly
    within :data:`DEDUP_RADIUS_M` (the earliest node on a tie)."""
    candidates = [
        fid for fid, n in graph.nodes.items()
        if n.provenance == "detected" and same_class(n, node.class_name)
    ]
    if not candidates:
        return None
    cents = np.asarray([graph.nodes[fid].centroid for fid in candidates], dtype=np.float64)
    d = np.hypot(cents[:, 0] - float(node.centroid[0]), cents[:, 1] - float(node.centroid[1]))
    nearest = int(np.argmin(d))
    return candidates[nearest] if d[nearest] < DEDUP_RADIUS_M / float(graph.cell_size_m) else None


# ---------------------------------------------------------------------------
# Tracked detections: by track id, then by 3D voxel coverage
# ---------------------------------------------------------------------------


# 3D coverage thresholds, two rules OR'd: "inside" (most of what SAM saw lies
# in the candidate: a partial view) and "covers" (the detection covers most of
# the candidate: a wide mask spanning several small nodes).
FRAC_IN_PREBAKE_MIN = 0.5  # inside rule (inter / |sam_voxels|)
FRAC_OF_PREBAKE_MIN_COVERS = 0.5  # covers rule (inter / |candidate_voxels|)
Z_GAP_MAX_M = (
    2.0  # absorbs depth noise at bases and SAM mask-edge wobble
)


def _rules_match(frac_in_pb: float, frac_of_pb: float) -> bool:
    """Combined match predicate. Returns True when either rule fires."""
    inside_rule = frac_in_pb >= FRAC_IN_PREBAKE_MIN
    covers_rule = frac_of_pb >= FRAC_OF_PREBAKE_MIN_COVERS
    return inside_rule or covers_rule


def _voxel_keys(graph: ObjectGraph, fid: str, node: MapObject) -> tuple[int, tuple[float, float], np.ndarray] | None:
    """A node's voxel count, z range and sorted unique voxel keys, or ``None``
    without voxels. Cached on the graph per voxel array (updates replace the
    array, never mutate it).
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
    """The detected node for ``track_id``: exact track id, else, among
    same-class nodes passing the z gap gate, the one :func:`_rules_match`
    fires on that shares the most voxels; ``None`` when neither finds one.
    """
    for fid, node in graph.nodes.items():
        if node.provenance == "detected" and node.track_id == track_id:
            return fid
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
    """:func:`_find_track_3d` over one of ``upsert_tracked_detected_batch``'s
    records."""
    return _find_track_3d(
        graph,
        replace["track_id"],
        class_name=replace["base_node"].class_name,
        voxel_set=replace["voxel_set"],
        voxel_z_range=replace["voxel_z_range"],
    )
