"""Runtime graph mutation — shares the GPU edge-build path with the bake.

Detected-node insertion runs the same mask-based rule table that
``build_object_graph`` uses offline: overlap + dilation counts from a
tile-streamed matmul, classified into contains / overlaps / adjacent /
None, plus centroid distance and cardinal direction. The only tag that
separates a runtime node from a prebake node is
``MapObject.provenance="detected"`` plus its per-observation counters
(``first_seen_t``, ``last_seen_t``, ``observation_count``,
``confidence``, ``semantic_attributes`` running aggregates).

To avoid recomputing the N^2 bake each upsert, the mask stack from the
bake is cached on ``ObjectGraph._mask_cache``. Each upsert extends the
stack by K new rows and computes the K x N0 (plus K x K) matmul via
:func:`world_state.graph.edge_ops.edges_for_new_rows`, reusing the
bake's streamed-matmul helper. Incremental edges append to a cached
``graph._edge_columns`` so a LazyEdgeDict still materialises them on
demand — consumers iterate ``graph.edges[fid]`` without knowing whether
a node came from the bake or runtime.

CuPy is the production backend. ``edges_for_new_rows`` falls back to a
plain numpy matmul when cupy is unavailable, so unit tests on CPU-only
dev boxes keep working.
"""

from __future__ import annotations

import contextlib
import logging
import math
import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np

log = logging.getLogger(__name__)

from worlds.sws.graph.edge_ops import CARDINAL_ORDER, _REL_CODE_TO_NAME, concat_edge_columns, edges_for_new_rows
from worlds.sws.graph.classmap import (
    VOXEL_LENGTH_M,
    coverage_metrics,
    voxel_z_range as _voxel_set_z_range,
    voxelize_prebake,
    z_ranges_compatible,
)
from worlds.sws.graph.mask_belief import (
    MaskBelief,
    update_mask_belief,
)
from worlds.sws.graph.mask_cache import MaskCache, attach_mask_cache, dilate_masks_batch_g, get_mask_cache, infer_grid_shape
from worlds.sws.graph.model import MapObject, ObjectGraph, SpatialEdge


# Cap on embeddings stored per prebake node; bounds the serialised
# prebake_evidence.json size and the in-memory aggregate at ~16 * embedding_dim
# floats per node. SAM 3.1 detections rarely contribute embeddings today, but
# the cap keeps future per-frame DINO-style embeddings from snowballing.
_PREBAKE_EVIDENCE_EMBEDDING_CAP = 16


@dataclass
class TrackContribution:
    """Per-track ledger of one track's accumulated fold onto a prebake.

    Every entry in :attr:`PrebakeEvidence.per_track` is the cumulative
    contribution of one ``track_id`` to the parent prebake across every
    frame the matcher attributed it to that prebake. The aggregate
    counters on :class:`PrebakeEvidence` are the sum of all
    TrackContribution entries; subtracting one entry from the aggregate
    is what makes a revoke exact.
    """

    confidence_sum_added: float = 0.0
    observation_count_added: int = 0
    attribute_increments: dict[str, dict[str, int]] = field(default_factory=dict)
    evidence_refs_added: list[str] = field(default_factory=list)
    embeddings_added_count: int = 0
    first_added_t: float | None = None
    last_added_t: float | None = None


@dataclass
class PrebakeEvidence:
    """SAM evidence aggregated onto a prebake node.

    The prebake's geometry (cells, bbox, centroid, altitude_m, height_m,
    contour) is authoritative and immutable; this sidecar carries the
    per-observation signal SAM produces (confidence, attributes,
    embeddings, track ids) without mutating the MapObject.

    Every fold is also recorded in :attr:`per_track` so a lazy-revoke
    can subtract the exact contribution of one track from the aggregate
    counters when the lifecycle state machine in
    ``worlds.search.agentic`` switches or detaches a track's attribution.
    """

    confidence_sum: float = 0.0
    observation_count: int = 0
    attributes: dict[str, dict[str, int]] = field(default_factory=dict)
    embeddings: list[list[float]] = field(default_factory=list)
    track_ids: set[str] = field(default_factory=set)
    evidence_refs: list[str] = field(default_factory=list)
    first_seen_t: float | None = None
    last_seen_t: float | None = None
    per_track: dict[str, TrackContribution] = field(default_factory=dict)

    @property
    def confidence(self) -> float:
        n = self.observation_count
        return self.confidence_sum / n if n > 0 else 0.0


def get_prebake_evidence(graph: ObjectGraph) -> dict[str, PrebakeEvidence]:
    """Return the per-graph prebake-evidence sidecar, creating it lazily."""
    return graph.__dict__.setdefault("_prebake_evidence", {})


def fold_prebake_evidence(
    graph: ObjectGraph,
    prebake_fid: str,
    *,
    base_node: MapObject,
    confidence: float,
    track_id: str,
    now: float,
    evidence_id: str | None = None,
) -> None:
    """Fold one SAM observation onto the prebake-evidence sidecar.

    Increments observation_count, accumulates confidence, unions the
    track_id, merges open-vocab semantic attributes as count buckets,
    and (capped) appends the embedding. Does not touch the prebake
    :class:`MapObject`.

    ``base_node.semantic_attributes`` arrives as ``{key: {value: count}}``
    (see :func:`worlds.search.agentic._detection_to_mapobject`); we add
    those per-observation counts onto the running aggregate so repeat
    observations of the same colour / material reinforce each other.
    """
    bucket = get_prebake_evidence(graph)
    ev = bucket.setdefault(prebake_fid, PrebakeEvidence())
    tid = str(track_id)
    contrib = ev.per_track.setdefault(tid, TrackContribution())
    ev.observation_count += 1
    contrib.observation_count_added += 1
    ev.confidence_sum += float(confidence)
    contrib.confidence_sum_added += float(confidence)
    ev.track_ids.add(tid)
    if ev.first_seen_t is None or now < ev.first_seen_t:
        ev.first_seen_t = float(now)
    if ev.last_seen_t is None or now > ev.last_seen_t:
        ev.last_seen_t = float(now)
    if contrib.first_added_t is None or now < contrib.first_added_t:
        contrib.first_added_t = float(now)
    if contrib.last_added_t is None or now > contrib.last_added_t:
        contrib.last_added_t = float(now)
    if evidence_id and evidence_id not in ev.evidence_refs:
        ev.evidence_refs.append(evidence_id)
        contrib.evidence_refs_added.append(evidence_id)
    for key, value_counts in (
        getattr(base_node, "semantic_attributes", None) or {}
    ).items():
        bucket_key = str(key)
        ev.attributes.setdefault(bucket_key, {})
        contrib.attribute_increments.setdefault(bucket_key, {})
        for value, count in (value_counts or {}).items():
            bucket_val = str(value)
            cnt = int(count)
            ev.attributes[bucket_key][bucket_val] = (
                ev.attributes[bucket_key].get(bucket_val, 0) + cnt
            )
            contrib.attribute_increments[bucket_key][bucket_val] = (
                contrib.attribute_increments[bucket_key].get(bucket_val, 0) + cnt
            )
    if (
        base_node.embedding is not None
        and len(ev.embeddings) < _PREBAKE_EVIDENCE_EMBEDDING_CAP
    ):
        ev.embeddings.append([float(x) for x in base_node.embedding])
        contrib.embeddings_added_count += 1


def revoke_track_contribution(
    graph: ObjectGraph,
    track_id: str,
    *,
    only_fids: Iterable[str] | None = None,
) -> list[str]:
    """Subtract one track's accumulated fold from every prebake it touched.

    Walks the per-graph prebake-evidence bucket, pops
    :class:`TrackContribution` ledger entries for ``track_id``, and
    subtracts each ledger entry from the parent aggregate counters. The
    track is removed from :attr:`PrebakeEvidence.track_ids`, the
    evidence refs the track added are dropped, and the trailing ``N``
    embeddings (where ``N`` is :attr:`TrackContribution.embeddings_added_count`)
    are popped from the embeddings list. Empty attribute buckets are
    pruned.

    Returns the list of prebake fids the track was revoked from. When
    ``only_fids`` is provided, scoping is limited to those fids; other
    prebakes the track may have folded onto are left untouched.
    """
    bucket = get_prebake_evidence(graph)
    if not bucket:
        return []
    tid = str(track_id)
    targets = set(only_fids) if only_fids is not None else None
    revoked: list[str] = []
    for fid, ev in bucket.items():
        if targets is not None and fid not in targets:
            continue
        contrib = ev.per_track.pop(tid, None)
        if contrib is None:
            continue
        ev.observation_count = max(
            0, ev.observation_count - contrib.observation_count_added
        )
        ev.confidence_sum = max(0.0, ev.confidence_sum - contrib.confidence_sum_added)
        ev.track_ids.discard(tid)
        for ref in contrib.evidence_refs_added:
            try:
                ev.evidence_refs.remove(ref)
            except ValueError:
                pass
        if contrib.embeddings_added_count > 0:
            # Embeddings are appended in fold order; pop the trailing N as
            # the cheapest revocation. The set is unordered for downstream
            # consumers, so LIFO removal is safe.
            keep = max(0, len(ev.embeddings) - contrib.embeddings_added_count)
            del ev.embeddings[keep:]
        for key, value_counts in list(contrib.attribute_increments.items()):
            agg = ev.attributes.get(key)
            if agg is None:
                continue
            for value, count in value_counts.items():
                agg[value] = max(0, agg.get(value, 0) - int(count))
                if agg[value] == 0:
                    agg.pop(value, None)
            if not agg:
                ev.attributes.pop(key, None)
        revoked.append(fid)
    return revoked


def _centroid_distance_m(a: MapObject, b: MapObject, cell_size_m: float) -> float:
    dr = a.centroid[0] - b.centroid[0]
    dc = a.centroid[1] - b.centroid[1]
    return math.hypot(dr, dc) * float(cell_size_m)


def _flat_mask_for_node(node: MapObject, H: int, W: int) -> np.ndarray:
    """Rasterise ``node.cells`` (or its bbox fallback) into an (H, W) bool mask.

    Detected nodes that arrive with the perception adapter's
    ``tile_cells`` populated produce a tight mask; nodes that only
    carry a bbox produce a filled-rectangle mask (conservative).
    """
    mask = np.zeros((H, W), dtype=bool)
    cells = getattr(node, "cells", None)
    if cells is not None:
        cells_arr = np.asarray(cells, dtype=np.int64).reshape(-1, 2)
        if cells_arr.size:
            rs = cells_arr[:, 0]
            cs = cells_arr[:, 1]
            valid = (rs >= 0) & (rs < H) & (cs >= 0) & (cs < W)
            if np.any(valid):
                mask[rs[valid], cs[valid]] = True
                return mask
    r0, c0, r1, c1 = node.bbox
    r0 = max(0, int(r0))
    c0 = max(0, int(c0))
    r1 = min(H - 1, int(r1))
    c1 = min(W - 1, int(c1))
    if r1 >= r0 and c1 >= c0:
        mask[r0 : r1 + 1, c0 : c1 + 1] = True
    return mask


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
    that the matcher checks alongside the tree, preserving the
    order-sensitive semantics of the legacy helper.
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

        Returns a mapping ``batch_index -> (earliest_j, d_cells)`` —
        for each node ``j`` whose centroid is within ``dedup_radius_m``
        of an earlier node ``i < j`` in this batch, the lowest such
        ``i`` (the earliest-sibling-wins legacy semantics).

        Replaces the per-node O(N_fresh) ``np.linalg.norm`` rescan
        previously done inside :meth:`match`. Saves ~1.4 s on the
        cambridge 'building' workload (3478 detections, K^2 fresh
        scans = ~12M ops -> one ``query_pairs`` per class).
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
            # per j — matches the legacy ``argmin`` over the
            # ascending-order fresh bucket which would have returned the
            # earliest insert at min distance.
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
        best_d_cells = float("inf")

        # Static bucket: O(1) dict lookup if the caller pre-batched via
        # :meth:`prepare_static`, otherwise fall back to a single-node
        # tree query.
        cached = self._static_match_cache.get(id(node))
        if cached is not None:
            best_fid, best_d_cells = cached
        else:
            tree = self._static_trees.get(cls)
            if tree is not None:
                target = np.asarray(node.centroid, dtype=np.float32)
                d, i = tree.query(target, k=1, distance_upper_bound=radius_cells)
                d_f = float(d)
                if np.isfinite(d_f):
                    idx = int(i)
                    if 0 <= idx < len(self._static_fids[cls]):
                        best_d_cells = d_f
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
        Class bucketing handles compatibility — incompatible-class
        candidates live in different buckets, so a class-conflicting
        mask overlap naturally mints a fresh node.
        """
        bucket = self._class_to_detected_fids.get(node.class_name)
        if not bucket or cache is None:
            return None
        flat = _flat_mask_for_node(node, cache.H, cache.W).reshape(-1)
        if not bool(flat.any()):
            return None
        all_iou = cache.iou_against_mask(flat)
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
        :meth:`prepare_within_batch`, so the per-class ``_fresh_cents``
        list is no longer maintained — that's what made the per-call
        ``match`` O(N_fresh) and dominated the 'building' fold."""
        if node.embedding is not None:
            cls = node.class_name
            self._embeds.setdefault(cls, []).append((fid, list(node.embedding)))
        self._class_to_detected_fids.setdefault(node.class_name, []).append(fid)


# Runtime perception buckets (from ``perception.class_hint.resolve_class_hint``)
# emit plural, open-vocab keys; CityRefer prebake stores singular per-type
# ``category`` values. The matcher needs a small bridge so a ``buildings``
# detection can attach to a ``building`` footprint.
#
# Kept local to the matcher so ``class_hint.py`` stays open-vocab — this map
# is the bake's bookkeeping, not the perception contract.
_PREBAKE_CLASS_ALIASES: dict[str, tuple[str, ...]] = {
    "buildings": ("building",),
    "roads": ("road", "footpath"),
    "natural": ("vegetation",),
    "pois": ("street_furniture", "car", "wall"),
    "landuse": ("ground", "parking"),
    "water": ("water",),
    "parking": ("parking",),
}


def _class_compatible(prebake_cls: str, runtime_cls: str) -> bool:
    """Asymmetric string-class compatibility primitive.

    Used by the runtime↔runtime SAM mask dedup, where two SAM
    detections covering the same physical object share an open-vocab
    class string namespace. NOT used in the prebake-attribution
    matcher — that lane uses geometric overlap alone.

    Match precedence: identity → :data:`_PREBAKE_CLASS_ALIASES` alias →
    head-noun suffix match (the runtime class is a modifier-bearing
    phrase whose last whitespace-delimited token equals the prebake
    class, e.g. ``"white car"`` → ``"car"``, ``"residential house"`` →
    ``"house"``). The suffix rule lets SAM colour-tagged concepts fold
    onto the matching prebake CityRefer car/building/etc. node without
    enumerating every colour × class pair in the alias table.
    """
    if prebake_cls == runtime_cls:
        return True
    aliases = _PREBAKE_CLASS_ALIASES.get(runtime_cls)
    if aliases and prebake_cls in aliases:
        return True
    # Head-noun suffix: runtime is "<modifier> <prebake>" with the
    # prebake class as the rightmost token. Trailing-space boundary
    # keeps "car" from matching "scar" or "racecar".
    if (
        prebake_cls
        and runtime_cls
        and runtime_cls.endswith(" " + prebake_cls)
        and prebake_cls != runtime_cls
    ):
        return True
    return False


def _find_prebake_overlap_match_batch(
    graph: ObjectGraph,
    nodes: list[MapObject],
    hard_masks: list[np.ndarray],
    *,
    frac_in_prebake_min: float = 0.5,
    frac_of_prebake_min: float = 0.02,
) -> list[str | None]:
    """Batched counterpart to :func:`_find_prebake_overlap_match`.

    Computes overlap counts for K new masks against the cache's N rows
    in one ``streamed_matmul`` call (cupy-backed when available), then
    runs the per-detection scoring loop in pure Python over the (K, N)
    integer overlap matrix. K calls of (N, HW) matmul collapse to one
    (K, HW) @ (N, HW).T — same total work, but the GPU eats it.

    Returns a list of length K aligned with ``nodes`` / ``hard_masks``;
    each entry is the matched prebake fid or ``None``.
    """
    from worlds.sws.graph.edge_ops import streamed_matmul

    out: list[str | None] = [None] * len(nodes)
    cache = get_mask_cache(graph)
    if cache is None or len(cache) == 0 or not nodes:
        return out

    det_sizes = np.array([int(m.sum()) for m in hard_masks], dtype=np.int64)
    keep = np.flatnonzero(det_sizes > 0)
    if keep.size == 0:
        return out

    # Stack only the kept rows; cache uses uint8 flat layout already.
    HW = cache.H * cache.W
    new_M = np.empty((keep.size, HW), dtype=np.uint8)
    for out_i, src_i in enumerate(keep):
        new_M[out_i] = hard_masks[src_i].astype(np.uint8, copy=False).reshape(-1)

    # Use the GPU-resident mask buffer as the existing-side operand so we
    # don't re-upload the full N×HW matrix every concept (was a hidden
    # ~3-6 GB H2D transfer per call at city scale).
    overlaps = streamed_matmul(new_M, cache.gpu_M_view(len(cache)))  # (k_keep, N) int32
    cache_fids = cache.fids
    cell_counts = cache.cell_counts

    # Pre-bucket prebake rows by cache index so the inner loop only
    # walks prebake candidates. Class strings are kept for audit logging
    # but no longer gate attribution; geometric overlap above the
    # IoU thresholds is the only evidence the matcher needs. The SAM
    # open-vocab labels ("gray roof", "red wall") describe what is
    # visible from the air; CityRefer prebake categories ("building",
    # "car") describe what is structurally there. They look at the
    # same physical object from different angles, so a class-string
    # gate produced false negatives (a "gray roof" mask could not
    # attribute to a "building" prebake even when geometrically the
    # mask sat directly on top of it).
    prebake_cache_indices: list[int] = []
    prebake_classes: list[str] = []
    for idx, fid in enumerate(cache_fids):
        existing = graph.nodes.get(fid)
        if existing is None or existing.provenance != "prebaked":
            continue
        if int(cell_counts[idx]) == 0:
            continue
        prebake_cache_indices.append(idx)
        prebake_classes.append(existing.class_name)

    if not prebake_cache_indices:
        return out

    pb_idx_arr = np.array(prebake_cache_indices, dtype=np.int64)
    pb_cnt_arr = cell_counts[pb_idx_arr].astype(np.int64)

    for k_keep, k_src in enumerate(keep):
        det_size = int(det_sizes[k_src])
        node = nodes[k_src]
        # Fast-path scan of prebake-only rows; skip zero-overlap entries.
        row = overlaps[k_keep, pb_idx_arr]
        nz = np.flatnonzero(row > 0)
        if nz.size == 0:
            continue
        best_score = -1.0
        best_fid: str | None = None
        for j in nz.tolist():
            inter = int(row[j])
            pb_size = int(pb_cnt_arr[j])
            if pb_size == 0:
                continue
            frac_in_pb = inter / det_size
            if frac_in_pb < frac_in_prebake_min:
                continue
            frac_of_pb = inter / pb_size
            if frac_of_pb < frac_of_prebake_min:
                continue
            score = frac_in_pb * math.sqrt(frac_of_pb)
            if score > best_score:
                best_score = score
                best_fid = cache_fids[int(pb_idx_arr[j])]
        out[k_src] = best_fid
    return out


def _find_prebake_attributions(
    graph: ObjectGraph,
    node: MapObject,
    hard_mask: np.ndarray,
    *,
    frac_in_prebake_min: float = 0.5,
    frac_of_prebake_min_inside: float = 0.02,
    frac_of_prebake_min_covers: float = 0.5,
) -> list[tuple[str, float, float]]:
    """Return every prebake fid the mask attributes to, with overlap stats.

    Many-to-one attribution: one SAM mask can legitimately cover several
    small prebake nodes (e.g., a row of townhomes the scene graph stores
    as five individual buildings, or a parking lot of cars all in one
    "car" mask). A prebake is included if EITHER of these holds:

      * **Inside rule** — ``frac_in_pb >= frac_in_prebake_min`` AND
        ``frac_of_pb >= frac_of_prebake_min_inside``. The detection
        sits mostly inside this one prebake.
      * **Covers rule** — ``frac_of_pb >= frac_of_prebake_min_covers``.
        The mask covers most of this prebake's footprint, even if the
        mask is much bigger than the prebake (row-of-houses case).

    Returns a list of ``(prebake_fid, frac_in_pb, frac_of_pb)`` tuples
    sorted by ``frac_of_pb`` descending (the "primary" attribution is
    ``out[0]`` when the list is non-empty). Tie-breaks alphabetically
    on ``prebake_fid`` so a multi-view stream gets the same primary id
    every time it sees the same physical scene.

    Geometric overlap above the IoU thresholds is the only gate;
    the prebake's class label is recorded for audit but does not
    filter candidates. SAM open-vocab labels describe what is
    visible from the air, prebake categories describe what is
    structurally there, and a class-string filter rejected too many
    geometrically-valid attributions.
    """
    cache = get_mask_cache(graph)
    if cache is None or len(cache) == 0:
        return []
    det_size = int(hard_mask.sum())
    if det_size == 0:
        return []
    overlaps = cache.overlap_with(hard_mask.reshape(-1))
    if overlaps.size == 0:
        return []
    out: list[tuple[str, float, float]] = []
    cell_counts = cache.cell_counts
    for i, fid in enumerate(cache.fids):
        inter = int(overlaps[i])
        if inter == 0:
            continue
        existing = graph.nodes.get(fid)
        if existing is None or existing.provenance != "prebaked":
            continue
        pb_size = int(cell_counts[i])
        if pb_size == 0:
            continue
        frac_in_pb = inter / det_size
        frac_of_pb = inter / pb_size
        inside_rule = (
            frac_in_pb >= frac_in_prebake_min
            and frac_of_pb >= frac_of_prebake_min_inside
        )
        covers_rule = frac_of_pb >= frac_of_prebake_min_covers
        if inside_rule or covers_rule:
            out.append((fid, float(frac_in_pb), float(frac_of_pb)))
    # Sort primary by frac_of_pb desc; tie-break by fid for stable
    # primary selection across views.
    out.sort(key=lambda row: (-row[2], row[0]))
    return out


def _find_prebake_overlap_match(
    graph: ObjectGraph,
    node: MapObject,
    hard_mask: np.ndarray,
    *,
    frac_in_prebake_min: float = 0.5,
    frac_of_prebake_min: float = 0.02,
) -> str | None:
    """Return the best-scoring prebake fid whose mask overlaps ``hard_mask``,
    or ``None`` if no compatible prebake meets the overlap thresholds.

    Match score rewards detections that sit *inside* a prebake footprint
    (``|S ∩ P| / |S|``, the SAM mask covered by the prebake polygon) and
    penalises vanishing prebake coverage (``|S ∩ P| / |P|``). A tiny SAM
    mask sitting on one wing of a large prebake building still attaches —
    that is the intended behaviour, since centroid proximity fails on row-
    of-houses footprints.

    Never merges: the caller writes the returned id onto ``node
    .matched_prebake_id`` as a bookkeeping link. Prebake rows stay immutable.

    Geometric overlap above the IoU thresholds is the only gate;
    the prebake's class label does not filter candidates. SAM
    open-vocab labels and CityRefer category labels describe the
    same physical object at different granularities.
    """
    cache = get_mask_cache(graph)
    if cache is None:
        return None
    if len(cache) == 0:
        return None
    det_size = int(hard_mask.sum())
    if det_size == 0:
        return None
    overlaps = cache.overlap_with(hard_mask.reshape(-1))
    if overlaps.size == 0:
        return None
    best: tuple[float, str] | None = None
    cell_counts = cache.cell_counts
    for i, fid in enumerate(cache.fids):
        inter = int(overlaps[i])
        if inter == 0:
            continue
        existing = graph.nodes.get(fid)
        if existing is None or existing.provenance != "prebaked":
            continue
        pb_size = int(cell_counts[i])
        if pb_size == 0:
            continue
        frac_in_pb = inter / det_size
        frac_of_pb = inter / pb_size
        if frac_in_pb < frac_in_prebake_min:
            continue
        if frac_of_pb < frac_of_prebake_min:
            continue
        score = frac_in_pb * math.sqrt(frac_of_pb)
        if best is None or score > best[0]:
            best = (score, fid)
    return best[1] if best else None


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


_INGEST_CAPTURE_SEQ = 0


def _maybe_capture_ingest_call(payload: dict) -> None:
    """Pickle one live ingest call when ``WS_INGEST_CAPTURE_DIR`` is set.

    Inert in production (no env var → immediate return). When set, every
    non-empty :func:`upsert_tracked_detected_batch` call — the only live
    per-stop flight ingest path — is dumped in arrival order as
    ``call_NNNNNN.pkl``. ``scripts/replay_ingest.py`` replays these into
    a freshly loaded prebake graph to iterate on ingest speed offline
    with a byte-identical-output gate — no flight, no LLM, no SAM.
    """
    capture_dir = os.environ.get("WS_INGEST_CAPTURE_DIR")
    if not capture_dir:
        return
    import pickle

    global _INGEST_CAPTURE_SEQ
    seq = _INGEST_CAPTURE_SEQ
    _INGEST_CAPTURE_SEQ += 1
    os.makedirs(capture_dir, exist_ok=True)
    with open(os.path.join(capture_dir, f"call_{seq:06d}.pkl"), "wb") as fh:
        pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)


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

    Prebake nodes are never mutated — dedup matches only detected nodes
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
    # ``graph.nodes`` / ``edges`` / ``MaskCache._M_buf`` / etc. is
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

    # Pass 1: dedup-or-fresh decisions and mask rasterization. We hold
    # off on the prebake-overlap match (heavy, per-detection (N, HW)
    # matmul) until we've collected every fresh mask, then run one
    # batched (K, HW) @ (N, HW).T matmul through ``streamed_matmul``
    # (cupy when available). Same total work, ~100× wall-clock at
    # K=5000 vs the K-call CPU loop. Dedup also uses a class-bucketed
    # snapshot so per-new-node matching is one ``np.linalg.norm`` over
    # same-class rows instead of a Python scan over every detected node.
    # Sub-phase timing for the ingest profiler. Set
    # ``SEARCH_PROFILE_INGEST=1`` and the per-concept fold logs each
    # phase's wall time. Free when the env flag is off.
    _profile = os.environ.get("SEARCH_PROFILE_INGEST", "").strip() in (
        "1",
        "true",
        "True",
    )
    _phase_t: dict[str, float] = {}
    _t0 = time.monotonic() if _profile else 0.0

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
    if _profile:
        _phase_t["dedup_prep"] = (time.monotonic() - _t0) * 1000.0
        _t0 = time.monotonic()
    resolved_ids: list[str] = []
    fresh_nodes: list[MapObject] = []
    # Defer mask rasterization until after pass1 finishes — collect the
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
        # Class bucketing handles incompatible classes — a "car"
        # detection whose mask overlaps an existing "building" never
        # matches because the buckets are disjoint.
        matched: str | None = None
        if node.cells is not None or node.cell_count > 1:
            matched = dedup.match_by_iou(node, iou_threshold=iou_threshold, cache=cache)
        if matched is None:
            # Combine static-cache hit + within-batch earliest sibling;
            # take whichever is closer (matches legacy ``argmin`` order
            # over the merged static + fresh bucket).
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
        # Bookkeeping for the embedding-similarity fallback only —
        # within-batch centroid dedup is already pre-baked above.
        dedup.add(fid, node)

    # Batch rasterization: one (K_fresh, H, W) bool buffer, filled by
    # vectorised cells/bbox writes. Replaces K_fresh × np.zeros((H,W))
    # allocations + the eventual list-to-3D copy with one zero-fill +
    # in-place writes. For 'vegetation' (K_fresh=4196 on a 433×447 grid)
    # this drops ~800 MB of zero-init work to a single contiguous one.
    if fresh_nodes:
        H_grid, W_grid = cache.grid_shape
        fresh_masks_bool = np.zeros((len(fresh_nodes), H_grid, W_grid), dtype=bool)
        for i, hint_i in enumerate(fresh_cells_hints):
            if hint_i:
                cells_arr = np.asarray(hint_i, dtype=np.int64)
                if cells_arr.size:
                    rs = cells_arr[:, 0]
                    cs = cells_arr[:, 1]
                    valid = (rs >= 0) & (rs < H_grid) & (cs >= 0) & (cs < W_grid)
                    fresh_masks_bool[i, rs[valid], cs[valid]] = True
            else:
                r0, c0, r1, c1 = fresh_bboxes_for_mask[i]
                r0c = max(0, int(r0))
                c0c = max(0, int(c0))
                r1c = min(H_grid - 1, int(r1))
                c1c = min(W_grid - 1, int(c1))
                if r1c >= r0c and c1c >= c0c:
                    fresh_masks_bool[i, r0c : r1c + 1, c0c : c1c + 1] = True
        fresh_masks: list[np.ndarray] = [
            fresh_masks_bool[i] for i in range(len(fresh_nodes))
        ]
    else:
        fresh_masks_bool = np.zeros((0, *cache.grid_shape), dtype=bool)
        fresh_masks = []

    # Pass 2: batched prebake-overlap matching. One (K, HW) @ (N, HW).T
    # matmul replaces K per-node calls; cupy when available, numpy
    # fallback otherwise.
    if fresh_nodes:
        prebake_ids = _find_prebake_overlap_match_batch(graph, fresh_nodes, fresh_masks)
        for node, pb_id in zip(fresh_nodes, prebake_ids):
            node.matched_prebake_id = pb_id

    if not fresh_nodes:
        if out_stats is not None:
            out_stats["n_inserted"] = int(out_stats.get("n_inserted", 0)) + n_inserted
            out_stats["n_deduped"] = int(out_stats.get("n_deduped", 0)) + n_deduped
        if _profile:
            log.info(
                "[ingest_profile] K=%d n0=%d all_deduped phase_ms=%s",
                len(nodes_list),
                len(cache),
                {k: round(v, 1) for k, v in _phase_t.items()},
            )
        return resolved_ids

    if _profile:
        _phase_t["pass1_dedup"] = (time.monotonic() - _t0) * 1000.0
        _t0 = time.monotonic()

    # Snapshot existing stack sizes before we extend with the fresh
    # rows. The actual existing-row arrays are obtained via slicing
    # views below (``cache._M[:n0]``) — no copies needed since the
    # batch insert appends rows past ``n0`` without touching
    # ``cache._M_buf[:n0]``.
    n0 = cache._n

    # Build a single (K, H, W) uint8 stack for masks and another for
    # dilated masks. The cache batch insert, the new_M/new_Md edge
    # builder operands, and any later consumers all read C-order views
    # of the same buffer — no bool->uint8 round-trips, no
    # ``np.vstack`` of 3363 individual rows.
    K = len(fresh_nodes)
    H, W = cache.grid_shape
    # Single bool->uint8 conversion of the already-3D fresh_masks_bool
    # buffer. The earlier list-of-2D copy loop is now redundant.
    fresh_masks_u8 = fresh_masks_bool.view(np.uint8)
    # Dilate directly on the GPU and keep the device stack — we feed it
    # straight into ``cache.add_batch`` which packs from device. Saves
    # ~800 MB of D2H + ~800 MB of H2D + a K-row Python copy compared to
    # the legacy ``dilate_masks_batch`` host roundtrip.
    fresh_dilated_g = dilate_masks_batch_g(fresh_masks_u8)
    # Materialise a host copy of the dilated stack into the cache's
    # ``_Md_buf`` so the host view stays consistent for legacy readers
    # (no consumer in the hot path needs it, but tests + IO do). One
    # contiguous D2H copy beats the per-row roundtrip.
    import cupy as cp  # local import — module already loads cupy

    fresh_dilated_u8 = cp.asnumpy(fresh_dilated_g.astype(cp.uint8))
    new_centroids_arr = np.asarray(fresh_centroids, dtype=np.float32)
    new_cell_counts_arr = np.asarray(fresh_cell_counts, dtype=np.int64)

    # Push the fresh rows into the cache in one vectorised block:
    # capacity grows once, K-row block assignment, ``fids`` /
    # ``_fid_to_idx`` extend in C-level loops. Replaces the per-row
    # ``cache.add`` loop + ``np.vstack`` (~1 s overhead on cambridge
    # 'building').
    if _profile:
        _phase_t["mask_dilate"] = (time.monotonic() - _t0) * 1000.0
        _t0 = time.monotonic()

    cache.add_batch(
        [n.id for n in fresh_nodes],
        fresh_masks_u8,
        fresh_dilated_u8,
        new_centroids_arr,
        new_cell_counts_arr,
        dilated_stack_g=fresh_dilated_g,
    )

    if _profile:
        _phase_t["cache_add_batch"] = (time.monotonic() - _t0) * 1000.0
        _t0 = time.monotonic()
    # Edge builder takes the (K, H*W) flattened views directly — zero
    # additional copies, since the uint8 stacks are already what the
    # cache stored.
    new_M = fresh_masks_u8.reshape(K, -1)
    new_Md = fresh_dilated_u8.reshape(K, -1)

    # Existing rows live on the GPU (``MaskCache`` mirrors host appends
    # to device + uint64-packed + bbox buffers). Passing the cupy +
    # pre-packed + bbox views lets ``edges_for_new_rows`` skip both the
    # per-call host->device transfer of the existing matrix (~6 GB at
    # city scale) AND the per-concept packbits work, AND further skip
    # per-pair popcount work when the bboxes are disjoint.
    new_extents_g = cache.gpu_cell_extent_view(n0 + K)[n0:]  # (K, 4) int32
    # ``existing_Md`` is left as ``None`` — the packbits path uses the
    # pre-packed view (which we always pass at city scale, K*N >> 100k).
    # The fp16 path would need it, but never fires for cumulative ingest.
    columns = edges_for_new_rows(
        existing_M=cache.gpu_M_view(n0),
        existing_Md=None,
        existing_centroids=cache._centroids_buf[:n0],
        existing_cell_counts=cache._cell_counts_buf[:n0],
        new_M=new_M,
        new_Md=new_Md,
        new_centroids=new_centroids_arr,
        new_cell_counts=new_cell_counts_arr,
        base_idx=n0,
        cell_size_m=float(graph.cell_size_m),
        existing_M_pk=cache.gpu_M_packed_view(n0),
        existing_Md_pk=cache.gpu_Md_packed_view(n0),
        existing_extents=cache.gpu_cell_extent_view(n0),
        new_extents=new_extents_g,
    )

    if _profile:
        _phase_t["edges_kernel"] = (time.monotonic() - _t0) * 1000.0
        _t0 = time.monotonic()

    _apply_edge_columns(graph, cache, columns)
    _append_edge_columns_cache(graph, columns)

    if _profile:
        _phase_t["apply_edges"] = (time.monotonic() - _t0) * 1000.0

    # Seed empty edge lists for any newly inserted nodes that did not
    # pick up any neighbours — keeps ``graph.edges[fid]`` defined.
    for node in fresh_nodes:
        graph.edges.setdefault(node.id, [])

    if out_stats is not None:
        out_stats["n_inserted"] = int(out_stats.get("n_inserted", 0)) + n_inserted
        out_stats["n_deduped"] = int(out_stats.get("n_deduped", 0)) + n_deduped

    if _profile:
        log.info(
            "[ingest_profile] K=%d n0=%d K_fresh=%d phase_ms=%s",
            len(nodes_list),
            n0,
            len(fresh_nodes),
            {k: round(v, 1) for k, v in _phase_t.items()},
        )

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
    only scrubs already-materialised entries — un-materialised fids stay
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


def _view_excluding_row(
    cache: MaskCache, idx: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Return views of the cache's arrays with row ``idx`` removed — so
    we can re-emit edges for one node against every OTHER node without
    producing a self-edge.
    """
    keep = np.ones(len(cache), dtype=bool)
    keep[idx] = False
    M = cache._M[keep]
    Md = cache._Md[keep]
    cents = cache.centroids[keep]
    counts = cache.cell_counts[keep]
    fids = [fid for i, fid in enumerate(cache.fids) if i != idx]
    return M, Md, cents, counts, fids


# Z depth for the 3D MaskBelief grid_shape. 200 * 0.5 m = 100 m — covers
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


def _stamp_dedup_tag(
    node: MapObject,
    *,
    voxel_set: np.ndarray | None,
    voxel_z_range: tuple[float, float] | None,
    status: str,
    track_info: dict,
    prebake_info: dict | None,
) -> None:
    """Write the dedup record onto ``node.tags['dedup']`` as JSON. The
    engine layer reads this back into ``DetectedObject.metadata['dedup']``
    so downstream audit / dashboard consumers see one canonical schema."""
    rec = _dedup_record(
        voxel_set=voxel_set,
        voxel_z_range=voxel_z_range,
        status=status,
        track_info=track_info,
        prebake_info=prebake_info,
    )
    node.tags["dedup"] = json.dumps(rec)


def _stash_dedup_for_track(
    graph: ObjectGraph,
    *,
    track_id: str,
    voxel_set: np.ndarray | None,
    voxel_z_range: tuple[float, float] | None,
    status: str,
    track_info: dict,
    prebake_info: dict | None,
) -> None:
    """Record the dedup decision in a per-graph dict keyed by track_id.

    Used when the upsert resolves to a prebake node (which is immutable
    — we cannot stamp tags on it). The engine layer reads
    ``graph.__dict__['_dedup_by_track_id'][track_id]`` after the batch
    returns and copies the record onto the DetectedObject metadata.
    """
    rec = _dedup_record(
        voxel_set=voxel_set,
        voxel_z_range=voxel_z_range,
        status=status,
        track_info=track_info,
        prebake_info=prebake_info,
    )
    sidecar = graph.__dict__.setdefault("_dedup_by_track_id", {})
    sidecar[track_id] = rec


def _dedup_record(
    *,
    voxel_set: np.ndarray | None,
    voxel_z_range: tuple[float, float] | None,
    status: str,
    track_info: dict,
    prebake_info: dict | None,
    voxel_length_m: float = VOXEL_LENGTH_M,
) -> dict:
    """Assemble the production dedup record stamped on the detected node.

    Stamped onto ``MapObject.tags['dedup']`` as JSON so the engine /
    dashboard / audit tools can inspect every match decision after the
    fact. ``status`` is one of ``confirmed`` (prebake or detected match),
    ``new`` (no candidate above threshold), or ``confirmed_track`` (exact
    track_id reuse).
    """
    sam_count = 0
    if voxel_set is not None and voxel_set.shape[0]:
        sam_count = int(voxel_set.shape[0])
    rec: dict = {
        "status": status,
        "sam_voxel_count": sam_count,
        "voxel_length_m": float(voxel_length_m),
    }
    if voxel_z_range is not None:
        rec["z_extent_sam"] = [float(voxel_z_range[0]), float(voxel_z_range[1])]
    if prebake_info:
        rec["match_score"] = float(prebake_info.get("match_score", 0.0))
        if "candidates" in prebake_info:
            rec["candidates"] = prebake_info["candidates"]
        if "top3" in prebake_info:
            # Lifecycle state machine in worlds.search.agentic reads this to
            # drive strengthen / hold / switch / detach decisions per track.
            rec["top3"] = prebake_info["top3"]
        if "all_attribution_fids" in prebake_info:
            rec["all_attribution_fids"] = prebake_info["all_attribution_fids"]
        if status == "confirmed":
            match: dict = {}
            for key in (
                "fid",
                "prebake_class",
                "inter",
                "sam_voxel_count",
                "prebake_voxel_count",
                "frac_in_sam",
                "frac_of_prebake",
                "reverse_coverage",
                "z_extent_sam",
                "z_extent_prebake",
            ):
                if key in prebake_info:
                    match[key] = prebake_info[key]
            rec["match"] = match
        if "best_near_miss" in prebake_info and prebake_info["best_near_miss"]:
            rec["best_near_miss"] = prebake_info["best_near_miss"]
    elif track_info:
        if "primary" in track_info:
            rec["primary"] = track_info["primary"]
        rec["match_score"] = float(track_info.get("match_score", 0.0))
        if "candidates" in track_info:
            rec["candidates"] = track_info["candidates"]
        if track_info.get("best_near_miss"):
            rec["best_near_miss"] = track_info["best_near_miss"]
    return rec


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
        # Legacy 2D path: track-id exact match + mask-IoU fallback. No
        # mask_belief produced — that field stays ``None`` on the node.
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
        # Observation and belief both empty — nothing to upsert.
        return existing_fid or ""

    cell_count = int(hm_rows.size)
    centroid_rc = (int(round(float(hm_rows.mean()))), int(round(float(hm_cols.mean()))))
    bbox = (
        int(hm_rows.min()),
        int(hm_cols.min()),
        int(hm_rows.max()),
        int(hm_cols.max()),
    )

    if existing_fid is None:
        # Many-to-one attribution: when the projected mask covers one or
        # more prebake footprints, fold the observation onto every matched
        # prebake's evidence sidecar and return the *primary* fid. The
        # ``detected_<N>`` mint is skipped entirely. Prebake geometry stays
        # untouched. ``WORLD_STATE_DISABLE_PREBAKE_ATTRIBUTION=1`` reverts
        # to the unattributed mint path for A/B benchmarking.
        attributions: list[tuple[str, float, float]] = []
        prebake_match_info: dict | None = None
        prebake_match: str | None = None
        attr_info_3d: dict = {"top3": []}
        if not os.environ.get("WORLD_STATE_DISABLE_PREBAKE_ATTRIBUTION"):
            if (
                classmap is not None
                and voxel_set is not None
                and voxel_set.shape[0] > 0
                and voxel_z_range is not None
            ):
                attributions_3d, attr_info_3d = _find_prebake_attributions_3d(
                    graph,
                    voxel_set=voxel_set,
                    voxel_z_range=voxel_z_range,
                    sam_label=sam_label,
                    classmap=classmap,
                )
                attributions = [
                    (fid_, float(score), float(inter))
                    for fid_, score, inter in attributions_3d
                ]
            else:
                attributions = _find_prebake_attributions(graph, base_node, hard_mask)
        if attributions:
            for pb_fid, _score, _inter in attributions:
                fold_prebake_evidence(
                    graph,
                    pb_fid,
                    base_node=base_node,
                    confidence=float(confidence),
                    track_id=track_id,
                    now=now,
                    evidence_id=evidence_id,
                )
            primary_fid = attributions[0][0]
            primary_node = graph.nodes.get(primary_fid)
            attribution_info: dict | None = None
            if primary_node is not None:
                attribution_info = {
                    "fid": primary_fid,
                    "prebake_class": primary_node.class_name,
                    "inter": int(attributions[0][2]),
                    "match_score": float(attributions[0][1]),
                    "candidates": [
                        {"fid": f_, "match_score": float(s_), "inter": int(i_)}
                        for f_, s_, i_ in attributions
                    ],
                    "top3": list(attr_info_3d.get("top3", [])),
                    "all_attribution_fids": [f_ for f_, _, _ in attributions],
                }
            _stash_dedup_for_track(
                graph,
                track_id=track_id,
                voxel_set=voxel_set,
                voxel_z_range=voxel_z_range,
                status="confirmed",
                track_info=track_match_info,
                prebake_info=attribution_info,
            )
            # Default: the detection IS the prebake it landed on; the
            # ``detected_<N>`` mint is skipped and the prebake fid is
            # returned. Dual-node mode keeps the enrichment above AND falls
            # through to mint the discrete detection, so an object sitting
            # on a prebake (a car on a parking lot) enriches the lot yet
            # stays its own committable runtime node, linked to the prebake
            # it enriched via ``matched_prebake_id``.
            if not os.environ.get("WORLD_STATE_DUAL_NODE_DETECTION"):
                return primary_fid
            prebake_match = primary_fid
            prebake_match_info = attribution_info
        else:
            # No prebake attribution: mint a fresh detected_<N>. Stamp the
            # best near-miss prebake (3D when available, 2D fallback) on
            # ``matched_prebake_id`` so the audit link survives.
            if (
                classmap is not None
                and voxel_set is not None
                and voxel_set.shape[0] > 0
                and voxel_z_range is not None
            ):
                prebake_match, prebake_match_info = _find_prebake_match_3d(
                    graph,
                    voxel_set=voxel_set,
                    voxel_z_range=voxel_z_range,
                    sam_label=sam_label,
                    classmap=classmap,
                )
            else:
                prebake_match = _find_prebake_overlap_match(graph, base_node, hard_mask)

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
        base_node.matched_prebake_id = prebake_match
        _stamp_dedup_tag(
            base_node,
            voxel_set=voxel_set,
            voxel_z_range=voxel_z_range,
            status="new",
            track_info=track_match_info,
            prebake_info=prebake_match_info,
        )

        graph.nodes[fid] = base_node
        if graph.objects_by_class:
            graph.objects_by_class.setdefault(base_node.class_name, {})[fid] = base_node

        # Snapshot the pre-insert stacks, extend the cache, and run the
        # shared edge-build for this one new row against the existing
        # graph.
        existing_M = cache._M.copy()
        existing_Md = cache._Md.copy()
        existing_centroids = cache.centroids.copy()
        existing_cell_counts = cache.cell_counts.copy()
        n0 = existing_M.shape[0]
        cache.add(
            fid,
            hard_mask,
            centroid=(float(centroid_rc[0]), float(centroid_rc[1])),
            cell_count=cell_count,
        )
        new_idx = cache._fid_to_idx[fid]
        new_M = cache._M[new_idx : new_idx + 1]
        new_Md = cache._Md[new_idx : new_idx + 1]
        columns = edges_for_new_rows(
            existing_M=existing_M,
            existing_Md=existing_Md,
            existing_centroids=existing_centroids,
            existing_cell_counts=existing_cell_counts,
            new_M=new_M,
            new_Md=new_Md,
            new_centroids=np.array(
                [[float(centroid_rc[0]), float(centroid_rc[1])]], dtype=np.float32
            ),
            new_cell_counts=np.array([cell_count], dtype=np.int64),
            base_idx=n0,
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
    _stamp_dedup_tag(
        node,
        voxel_set=voxel_set,
        voxel_z_range=voxel_z_range,
        status="confirmed_track",
        track_info=track_match_info,
        prebake_info=None,
    )

    cache.replace(
        existing_fid,
        hard_mask,
        centroid=(float(centroid_rc[0]), float(centroid_rc[1])),
        cell_count=cell_count,
    )

    # Rebuild this row's edges: purge existing, then re-emit against all
    # other rows. The shared ``edges_for_new_rows`` handles the K=1-vs-
    # N0-other case natively.
    _purge_edges_for_fid(graph, cache, existing_fid)
    other_M, other_Md, other_centroids, other_counts, other_fids = _view_excluding_row(
        cache, cache._fid_to_idx[existing_fid]
    )
    my_idx = cache._fid_to_idx[existing_fid]
    # ``edges_for_new_rows.base_idx`` expects the new rows to append AFTER
    # the existing ones. We fake that by passing the row we just replaced
    # as "new" and everything else as "existing". ``_apply_edge_columns``
    # needs the fid list the column indices refer to, so build that.
    synthetic_fids = list(other_fids) + [existing_fid]
    columns = edges_for_new_rows(
        existing_M=other_M,
        existing_Md=other_Md,
        existing_centroids=other_centroids,
        existing_cell_counts=other_counts,
        new_M=cache._M[my_idx : my_idx + 1],
        new_Md=cache._Md[my_idx : my_idx + 1],
        new_centroids=cache.centroids[my_idx : my_idx + 1],
        new_cell_counts=cache.cell_counts[my_idx : my_idx + 1],
        base_idx=len(other_fids),
        cell_size_m=float(graph.cell_size_m),
    )
    if columns["src"].size > 0:
        # Remap src/dst from the synthetic-fid space back to the real
        # cache-fid space.
        synth_to_real = np.zeros(len(synthetic_fids), dtype=np.int32)
        for i, fid in enumerate(synthetic_fids):
            synth_to_real[i] = cache._fid_to_idx[fid]
        remapped_src = synth_to_real[columns["src"]]
        remapped_dst = synth_to_real[columns["dst"]]
        remapped = dict(columns)
        remapped["src"] = remapped_src
        remapped["dst"] = remapped_dst
        _apply_edge_columns(graph, cache, remapped)
        _append_edge_columns_cache(graph, remapped)
    return existing_fid


# Production match thresholds for the 3D voxel coverage matcher. Two
# rules OR'd together; a candidate is a match if either fires.
#   inside rule: most of what SAM saw is inside this candidate
#                — handles partial-side observations of one object.
#   covers rule: this SAM mask covers most of the candidate
#                — handles a wide SAM mask spanning several small prebakes
#                  (row-of-townhomes case).
# The 2D-era 2 % floor on inside_rule is gone. In 3D, class compat plus
# the z gap gate already reject the "tiny SAM blob inside a giant
# building" false-attribution case the floor used to guard against.
FRAC_IN_PREBAKE_MIN = 0.5  # inside rule (inter / |sam_voxels|)
FRAC_OF_PREBAKE_MIN_COVERS = 0.5  # covers rule (inter / |prebake_voxels|)
Z_GAP_MAX_M = (
    2.0  # SAM and candidate z ranges must overlap or be within this many meters
)
# 2.0 m absorbs depth-noise jitter at building bases and SAM mask boundary
# wobble that pushes voxels a meter or two outside the prebake's labelled
# z range. 1.0 m was too strict — a low-altitude oblique view of a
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
    CityNav bootstrap (``agentic.py`` calls ``load_classmap`` once per
    episode and stashes it as ``graph.__dict__['_classmap']``). Returns
    ``None`` when no classmap is attached, which routes callers back to
    the 2D legacy match path."""
    return graph.__dict__.get("_classmap")


def _prebake_voxel_set(
    graph: ObjectGraph,
    node: MapObject,
    classmap: dict,
) -> np.ndarray:
    """Materialize and cache a prebake node's voxel set.

    The voxelization is deterministic per ``(fid, classmap_id)``; we cache
    on ``graph.__dict__['_prebake_voxel_cache']`` so repeat matches don't
    re-voxelize every frame.
    """
    cache = graph.__dict__.setdefault("_prebake_voxel_cache", {})
    key = (node.id, id(classmap))
    hit = cache.get(key)
    if hit is not None:
        return hit
    cells = node.cells if node.cells is not None else []
    voxels = voxelize_prebake(node.class_name, cells, classmap)
    cache[key] = voxels
    return voxels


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


def _find_prebake_match_3d(
    graph: ObjectGraph,
    *,
    voxel_set: np.ndarray,
    voxel_z_range: tuple[float, float],
    sam_label: str | None,
    classmap: dict,
    z_gap_max_m: float = Z_GAP_MAX_M,
) -> tuple[str | None, dict]:
    """Best prebake match for a SAM detection via dual-rule 3D coverage.

    Loops over every prebake node, voxelizes each from the classmap
    on demand (cached per (fid, classmap id)), and picks the
    candidate with the highest absolute intersection count among
    those for which either the inside rule (most of SAM is inside
    the prebake) or the covers rule (SAM covers most of the prebake)
    fires under the z gap gate. Returns ``(fid, info)``. ``info``
    carries the candidate list and the best near-miss when no rule
    fires for any candidate.

    Geometric 3D voxel overlap is the only gate; the SAM label and
    the prebake's class label are not compared. SAM open-vocab
    labels describe what is visible from the air ("gray roof",
    "red wall", "white car"); CityRefer prebake categories describe
    what is structurally there ("building", "car"). The two
    vocabularies look at the same physical object at different
    granularities, so a class-string gate produced false negatives
    on every from-above view of a roof or facade.
    """
    info: dict = {
        "match_score": 0.0,
        "best_near_miss": None,
        "candidates": [],
        "top3": [],
    }
    if voxel_set.shape[0] == 0:
        return None, info
    best_inter = -1
    best_frac_in = 0.0
    best_frac_of = 0.0
    best_fid: str | None = None
    best_class: str | None = None
    best_voxels = np.empty((0, 3), dtype=np.int32)
    near_inter = 0
    near_frac_in = 0.0
    near_frac_of = 0.0
    near_fid: str | None = None
    near_class: str | None = None
    sam_voxel_count = int(voxel_set.shape[0])
    all_candidates: list[dict] = []
    for fid, node in graph.nodes.items():
        if node.provenance != "prebaked":
            continue
        cand_voxels = _prebake_voxel_set(graph, node, classmap)
        if cand_voxels.shape[0] == 0:
            continue
        cand_z = _voxel_set_z_range(cand_voxels)
        if not z_ranges_compatible(voxel_z_range, cand_z, gap_max_m=z_gap_max_m):
            continue
        inter, frac_in, frac_of = coverage_metrics(voxel_set, cand_voxels)
        if inter == 0:
            continue
        inside_rule = frac_in >= FRAC_IN_PREBAKE_MIN
        covers_rule = frac_of >= FRAC_OF_PREBAKE_MIN_COVERS
        fired = "inside" if inside_rule else ("covers" if covers_rule else None)
        z_overlap_m = _z_overlap_m(voxel_z_range, cand_z)
        all_candidates.append(
            {
                "fid": fid,
                "prebake_class": node.class_name,
                "inter": int(inter),
                "frac_in_sam": float(frac_in),
                "frac_of_prebake": float(frac_of),
                "sam_voxel_count": sam_voxel_count,
                "prebake_voxel_count": int(cand_voxels.shape[0]),
                "z_overlap_m": float(z_overlap_m),
                "gate_passed": bool(inside_rule or covers_rule),
                "fired_rule": fired,
            }
        )
        if (inside_rule or covers_rule) and inter > best_inter:
            best_inter = inter
            best_frac_in = frac_in
            best_frac_of = frac_of
            best_fid = fid
            best_class = node.class_name
            best_voxels = cand_voxels
        elif inter > near_inter:
            near_inter = inter
            near_frac_in = frac_in
            near_frac_of = frac_of
            near_fid = fid
            near_class = node.class_name
    all_candidates.sort(key=lambda r: (-r["inter"], r["fid"]))
    info["candidates"] = all_candidates
    info["top3"] = all_candidates[:3]
    info["all_attribution_fids"] = [best_fid] if best_fid is not None else []
    if best_fid is not None:
        cand_z = _voxel_set_z_range(best_voxels)
        info["fid"] = best_fid
        # match_score is the inside-rule score for back-compat with audit
        # tools; the full picture is in frac_in_sam + frac_of_prebake.
        info["match_score"] = float(best_frac_in)
        info["frac_in_sam"] = float(best_frac_in)
        info["frac_of_prebake"] = float(best_frac_of)
        info["inter"] = int(best_inter)
        info["sam_voxel_count"] = int(voxel_set.shape[0])
        info["prebake_voxel_count"] = int(best_voxels.shape[0])
        info["reverse_coverage"] = float(best_frac_of)
        info["z_extent_sam"] = [float(voxel_z_range[0]), float(voxel_z_range[1])]
        info["z_extent_prebake"] = [float(cand_z[0]), float(cand_z[1])]
        info["prebake_class"] = best_class
        return best_fid, info
    if near_fid is not None:
        info["best_near_miss"] = {
            "fid": near_fid,
            "prebake_class": near_class,
            "frac_in_sam": float(near_frac_in),
            "frac_of_prebake": float(near_frac_of),
            "inter": int(near_inter),
            "reason": "neither inside_rule nor covers_rule fired",
        }
    return None, info


def _find_prebake_attributions_3d(
    graph: ObjectGraph,
    *,
    voxel_set: np.ndarray,
    voxel_z_range: tuple[float, float],
    sam_label: str | None,
    classmap: dict,
    z_gap_max_m: float = Z_GAP_MAX_M,
) -> tuple[list[tuple[str, float, int]], dict]:
    """Many-to-one attribution variant.

    Returns ``(attributions, info)``. ``attributions`` is every prebake
    fid for which either the inside rule or the covers rule fires,
    sorted by intersection count descending; the primary attribution is
    the first entry. ``info`` carries the unfiltered ``top3`` list (by
    intersection count, regardless of gate firing) for the lifecycle
    state machine. A SAM mask spanning a row of townhomes attributes to
    each underlying building prebake (covers rule fires per building); a
    partial-side car observation attributes to just the car (inside rule
    fires on the car, no covers rule fires on anything bigger).
    """
    info: dict = {"top3": []}
    if voxel_set.shape[0] == 0:
        return [], info
    out: list[tuple[str, float, int]] = []
    all_candidates: list[dict] = []
    sam_voxel_count = int(voxel_set.shape[0])
    for fid, node in graph.nodes.items():
        if node.provenance != "prebaked":
            continue
        cand_voxels = _prebake_voxel_set(graph, node, classmap)
        if cand_voxels.shape[0] == 0:
            continue
        cand_z = _voxel_set_z_range(cand_voxels)
        if not z_ranges_compatible(voxel_z_range, cand_z, gap_max_m=z_gap_max_m):
            continue
        inter, frac_in, frac_of = coverage_metrics(voxel_set, cand_voxels)
        if inter == 0:
            continue
        inside_rule = frac_in >= FRAC_IN_PREBAKE_MIN
        covers_rule = frac_of >= FRAC_OF_PREBAKE_MIN_COVERS
        gate_passed = inside_rule or covers_rule
        fired = "inside" if inside_rule else ("covers" if covers_rule else None)
        all_candidates.append(
            {
                "fid": fid,
                "prebake_class": node.class_name,
                "inter": int(inter),
                "frac_in_sam": float(frac_in),
                "frac_of_prebake": float(frac_of),
                "sam_voxel_count": sam_voxel_count,
                "prebake_voxel_count": int(cand_voxels.shape[0]),
                "z_overlap_m": float(_z_overlap_m(voxel_z_range, cand_z)),
                "gate_passed": bool(gate_passed),
                "fired_rule": fired,
            }
        )
        if gate_passed:
            # Score the attribution by ``frac_in * sqrt(frac_of)`` — same
            # form the 2D path used so a primary picked by sort order is
            # comparable across the two paths.
            score = float(frac_in) * float(frac_of) ** 0.5
            out.append((fid, score, int(inter)))
    out.sort(key=lambda r: (-r[2], r[0]))
    all_candidates.sort(key=lambda r: (-r["inter"], r["fid"]))
    info["top3"] = all_candidates[:3]
    return out, info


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
    flat = np.zeros((cache.H, cache.W), dtype=bool)
    cells_arr = np.asarray(cells, dtype=np.int64).reshape(-1, 2)
    valid = (
        (cells_arr[:, 0] >= 0)
        & (cells_arr[:, 0] < cache.H)
        & (cells_arr[:, 1] >= 0)
        & (cells_arr[:, 1] < cache.W)
    )
    if not np.any(valid):
        return None
    flat[cells_arr[valid, 0], cells_arr[valid, 1]] = True
    all_iou = cache.iou_against_mask(flat.reshape(-1))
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
    the single-path code — they need per-track edge emission anyway and
    the matmul cost is K=1 regardless. Repeat-sight tracks share one
    batched ``edges_for_new_rows`` call with ``K = n_repeats``, which
    amortises the GPU round-trip when a frame delivers multiple tracked
    masks.

    Returns the node ids in input order (one per replace).

    Produces the same final edge set as looping
    :func:`upsert_tracked_detected` sequentially — the batched path runs
    all cache replaces + purges first, then computes all edges against
    the fully-updated cache, matching the sequential code's final state
    (each single call purges prior-track edges and recomputes with the
    latest masks).
    """
    if not replaces:
        return []
    _maybe_capture_ingest_call(
        {
            "replaces": replaces,
            "kwargs": {"grid_shape": grid_shape, "shrink_on_miss": shrink_on_miss},
        }
    )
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
    # ``_find_track`` lookup that returned non-None in this pass —
    # the assertion that "the second-pass lookup matches the first-pass
    # split" used to fire there.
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

    # Pre-attribution pass over fresh tracks: any mask whose projection
    # covers a compatible prebake footprint folds onto the prebake-evidence
    # sidecar and skips the ``detected_<N>`` mint. One batched matmul over
    # the full K fresh hard_masks replaces K per-call invocations.
    # ``hard_mask == grid_mask`` for fresh inserts (no prior MaskBelief),
    # so we use grid_mask directly. ``WORLD_STATE_DISABLE_PREBAKE_ATTRIBUTION=1``
    # bypasses this lane for A/B benchmarking.
    if fresh_calls and not os.environ.get("WORLD_STATE_DISABLE_PREBAKE_ATTRIBUTION"):
        classmap = _get_classmap(graph)
        # Per-detection routing: each fresh call routes through 3D when
        # it has a non-empty voxel_set AND the graph has a classmap;
        # otherwise it falls back to legacy 2D. One bad-apple detection
        # (no depth, empty voxel_set) used to force the entire batch to
        # 2D and produced spurious class-loose attributions for every
        # well-formed sibling detection in the same frame.
        voxel_eligible = [
            classmap is not None
            and r.get("voxel_set") is not None
            and r["voxel_set"].shape[0] > 0
            and r.get("voxel_z_range") is not None
            for r in fresh_calls
        ]
        attributed_fids: list[str | None] = [None] * len(fresh_calls)
        attributed_infos: list[dict | None] = [None] * len(fresh_calls)
        # 3D path: per-detection voxel coverage match. Each call is
        # O(N_prebakes) on sparse voxel intersections.
        for k, r in enumerate(fresh_calls):
            if not voxel_eligible[k]:
                continue
            fid_3d, info_3d = _find_prebake_match_3d(
                graph,
                voxel_set=r["voxel_set"],
                voxel_z_range=r["voxel_z_range"],
                sam_label=r.get("sam_label"),
                classmap=classmap,  # type: ignore[arg-type]
            )
            attributed_fids[k] = fid_3d
            attributed_infos[k] = info_3d
        # 2D legacy fallback for the detections without voxel data
        # (depth missing, mask too small). One batched matmul.
        legacy_indices = [k for k, ok in enumerate(voxel_eligible) if not ok]
        if legacy_indices:
            legacy_masks = [
                np.asarray(fresh_calls[k]["grid_mask"], dtype=bool)
                for k in legacy_indices
            ]
            legacy_bases = [fresh_calls[k]["base_node"] for k in legacy_indices]
            legacy_fids = _find_prebake_overlap_match_batch(
                graph, legacy_bases, legacy_masks
            )
            for k, fid_2d in zip(legacy_indices, legacy_fids):
                attributed_fids[k] = fid_2d
        attributed_calls: set[int] = set()
        for k, (r, pbf) in enumerate(zip(fresh_calls, attributed_fids)):
            if pbf is None:
                continue
            now_val = r.get("now")
            now_val = float(now_val) if now_val is not None else time.time()
            fold_prebake_evidence(
                graph,
                pbf,
                base_node=r["base_node"],
                confidence=float(r["confidence"]),
                track_id=r["track_id"],
                now=now_val,
                evidence_id=r.get("evidence_id"),
            )
            _stash_dedup_for_track(
                graph,
                track_id=r["track_id"],
                voxel_set=r.get("voxel_set"),
                voxel_z_range=r.get("voxel_z_range"),
                status="confirmed",
                track_info=r.get("_track_info") or {},
                prebake_info=attributed_infos[k],
            )
            # Locate this r in the original replaces list and stash the
            # prebake fid in results so the dispatch loop below skips it.
            for idx, rep in enumerate(replaces):
                if rep is r:
                    results[idx] = pbf
                    break
            attributed_calls.add(k)
        if attributed_calls:
            fresh_calls = [
                r for k, r in enumerate(fresh_calls) if k not in attributed_calls
            ]

    # Dispatch fresh tracks through the single-path so parity holds for
    # new-insertion edges. Attributed entries above already populated
    # ``results[idx]`` and were dropped from ``fresh_calls``, so this loop
    # only touches the unattributed remainder.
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
        _stamp_dedup_tag(
            node,
            voxel_set=voxel_set,
            voxel_z_range=voxel_z_range,
            status="confirmed_track",
            track_info={"primary": "track_id", "match_score": 1.0},
            prebake_info=None,
        )

        cache.replace(
            existing_fid,
            hard_mask,
            centroid=(float(centroid_rc[0]), float(centroid_rc[1])),
            cell_count=cell_count,
        )

        replaced_indices.append(cache._fid_to_idx[existing_fid])
        replaced_fids.append(existing_fid)

    # One batched purge over all replaced fids — avoids the per-track
    # linear scan of graph.edges that dominated the profile before B6.
    _purge_edges_for_fids_batch(graph, cache, replaced_fids)

    if not replaced_indices:
        # All repeats had empty masks after belief update — still record
        # fids for the caller.
        for idx, r in enumerate(replaces):
            if r in repeat_calls:
                fid = _find_track(graph, r["track_id"]) or ""
                results[idx] = fid
        return [results[i] for i in range(len(replaces))]

    # One batched edge recompute across all replaced rows.
    N = len(cache)
    replaced_set = set(replaced_indices)
    other_idx = np.array([i for i in range(N) if i not in replaced_set], dtype=np.int32)
    new_idx = np.array(replaced_indices, dtype=np.int32)

    existing_M = cache._M[other_idx]
    existing_Md = cache._Md[other_idx]
    existing_centroids = cache.centroids[other_idx]
    existing_cell_counts = cache.cell_counts[other_idx]

    new_M = cache._M[new_idx]
    new_Md = cache._Md[new_idx]
    new_centroids = cache.centroids[new_idx]
    new_cell_counts = cache.cell_counts[new_idx]

    columns = edges_for_new_rows(
        existing_M=existing_M,
        existing_Md=existing_Md,
        existing_centroids=existing_centroids,
        existing_cell_counts=existing_cell_counts,
        new_M=new_M,
        new_Md=new_Md,
        new_centroids=new_centroids,
        new_cell_counts=new_cell_counts,
        base_idx=int(other_idx.size),
        cell_size_m=float(graph.cell_size_m),
    )
    if columns["src"].size > 0:
        synth_to_real = np.empty(other_idx.size + new_idx.size, dtype=np.int32)
        synth_to_real[: other_idx.size] = other_idx
        synth_to_real[other_idx.size :] = new_idx
        remapped_src = synth_to_real[columns["src"]]
        remapped_dst = synth_to_real[columns["dst"]]
        remapped = dict(columns)
        remapped["src"] = remapped_src
        remapped["dst"] = remapped_dst
        _apply_edge_columns(graph, cache, remapped)
        _append_edge_columns_cache(graph, remapped)

    # Record the repeat fids back into results at their original indices.
    repeat_iter = iter(replaced_fids)
    for idx, r in enumerate(replaces):
        if r in repeat_calls and idx not in results:
            results[idx] = next(repeat_iter, "")
    return [results.get(i, "") for i in range(len(replaces))]
