"""Per-graph rasterized-mask cache used by the unified edge builder.

``build_object_graph`` has all cell masks in hand while constructing a tile,
so the bake path can compute overlap / adjacency against the full (N, H*W)
stack in one streamed matmul. When we add a detected node at runtime, we need
the same operand (an existing-nodes mask stack plus the new node's mask)
to compute identical edge semantics. The mask stack is not persisted to disk;
we rebuild it at episode startup from the per-tile ``features.json`` cells
(when available), falling back to the node's bounding box otherwise.

Callers attach a cache via :func:`attach_mask_cache`; :func:`upsert_detected`
then extends the stack with the new node each time a detection lands.
"""

from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path

import numpy as np

from worlds.sws.graph.cell_index import CellIndex
from worlds.sws.graph.model import MapObject, ObjectGraph

log = logging.getLogger("mask_cache")

_DILATION_STRUCT = np.ones((3, 3), dtype=bool)


_INITIAL_CAPACITY = 64


def _dilate_stack_g(stack_g):
    """3x3 binary dilation on a device-resident ``(K, H, W)`` bool stack.

    Returns a fresh device-resident bool array of the same shape; the
    caller is responsible for freeing or reusing ``stack_g``.
    """
    import cupy as cp

    out_g = stack_g.copy()
    for dh in (-1, 0, 1):
        for dw in (-1, 0, 1):
            if dh == 0 and dw == 0:
                continue
            shifted = cp.roll(stack_g, shift=(dh, dw), axis=(1, 2))
            if dh == -1:
                shifted[:, -1, :] = False
            elif dh == 1:
                shifted[:, 0, :] = False
            if dw == -1:
                shifted[:, :, -1] = False
            elif dw == 1:
                shifted[:, :, 0] = False
            out_g |= shifted
    return out_g


def dilate_masks_batch_g(masks_u8_3d: np.ndarray):
    """Device-output dilation. Takes ``(K, H, W) uint8`` host (or device)
    array and returns a ``(K, H, W) bool`` cupy array. Returns the device
    stack directly (no D2H download), so the caller can pack straight from
    the on-device dilated masks.
    """
    import worlds.sws.graph.edge_ops  # noqa: F401 - GPU probe
    import cupy as cp

    stack_g = cp.asarray(masks_u8_3d).astype(cp.bool_)
    return _dilate_stack_g(stack_g)


class MaskCache:
    """Holds the occupied cells of every node in an ``ObjectGraph``.

    State is indexed by node insertion order:

    * ``_cell_index`` : a :class:`CellIndex` holding each node's occupied
      cells plus a bucket index over the grid.
    * ``centroids`` : (N, 2) float32, row/col in grid units.
    * ``cell_counts`` : (N,) int64, size of each footprint.

    Runtime upserts call :meth:`add` with one new mask per node; overlap
    and adjacency against existing nodes come from the cell index, which
    scores a footprint against the rows sharing its grid neighbourhood.

    Storage is O(occupied cells), so it grows with mapped area rather
    than with area squared. The birmingham bake's 8,914 footprints hold
    286,587 cells between them, 1.15 MB against the 3.92 GB the same
    rows cost as an (N, H*W) uint8 matrix.

    ``centroids`` and ``cell_counts`` use amortised-growth capacity
    buffers: ``_n`` tracks the logical count and the public properties
    return views into ``[:_n]`` so callers never see trailing allocated
    rows.
    """

    def __init__(
        self,
        grid_shape: tuple[int, int],
        *,
        cell_size_m: float,
        initial_capacity: int = _INITIAL_CAPACITY,
    ) -> None:
        self.H = int(grid_shape[0])
        self.W = int(grid_shape[1])
        self.grid_shape: tuple[int, int] = (self.H, self.W)
        self.cell_size_m: float = float(cell_size_m)
        self._hw = self.H * self.W
        self.fids: list[str] = []
        self._fid_to_idx: dict[str, int] = {}
        self._n = 0
        self._capacity = max(1, int(initial_capacity))
        self._centroids_buf: np.ndarray = np.empty(
            (self._capacity, 2), dtype=np.float32
        )
        self._cell_counts_buf: np.ndarray = np.empty((self._capacity,), dtype=np.int64)
        # The occupancy store: one sorted flat-cell-id array per row plus
        # a bucket index, so edge construction and overlap queries score
        # a footprint against its neighbourhood instead of against every
        # existing row.
        self._cell_index = CellIndex(self.grid_shape)
        # Per-frame EDT pair cache: ``(fid_a, fid_b) -> nearest_distance_m``,
        # keyed by sorted tuple. Cleared via ``clear_pair_cache`` once per
        # runtime pump so detected-row mutations don't pollute the lookup.
        self._pair_distance_cache: dict[tuple[str, str], float] = {}
        # Per-fid long/short extent cache. Prebake masks are immutable so
        # the value is reusable forever; detected nodes whose masks change
        # land in :meth:`replace`, which evicts the affected fid.
        self._extent_cache: dict[str, tuple[float, float]] = {}

    def __len__(self) -> int:
        return len(self.fids)

    def __contains__(self, fid: str) -> bool:
        return fid in self._fid_to_idx

    def copy(self) -> "MaskCache":
        """Snapshot the cache so a sibling caller can append independently.

        Per-reasoner runtime graph clones each need their own detected-row
        namespace. Sharing a cache by reference lets one reasoner's
        ``cache.add(detected_0, ...)`` collide with another's, which silently
        drops the second insert and corrupts the index space passed to
        ``_apply_edge_columns``.
        """
        new = MaskCache.__new__(MaskCache)
        new.H = self.H
        new.W = self.W
        new.grid_shape = self.grid_shape
        new._hw = self._hw
        new.fids = list(self.fids)
        new._fid_to_idx = dict(self._fid_to_idx)
        new._n = self._n
        new._capacity = self._capacity
        new._centroids_buf = self._centroids_buf.copy()
        new._cell_counts_buf = self._cell_counts_buf.copy()
        new._cell_index = self._cell_index.copy()
        return new

    # ---- public views (slices into the capacity buffers) ------------------

    @property
    def centroids(self) -> np.ndarray:
        return self._centroids_buf[: self._n]

    @centroids.setter
    def centroids(self, _: np.ndarray) -> None:
        raise AttributeError(
            "MaskCache.centroids is a read-only view; assign through cache.centroids[idx] = ..."
        )

    @property
    def cell_counts(self) -> np.ndarray:
        return self._cell_counts_buf[: self._n]

    @cell_counts.setter
    def cell_counts(self, _: np.ndarray) -> None:
        raise AttributeError(
            "MaskCache.cell_counts is a read-only view; assign through cache.cell_counts[idx] = ..."
        )

    # ---- capacity management ---------------------------------------------

    def _grow(self, needed: int) -> None:
        """Double (or more) the centroid and cell-count buffers."""
        new_cap = self._capacity
        while new_cap < needed:
            new_cap *= 2
        cent_new = np.empty((new_cap, 2), dtype=np.float32)
        cnt_new = np.empty((new_cap,), dtype=np.int64)
        if self._n > 0:
            cent_new[: self._n] = self._centroids_buf[: self._n]
            cnt_new[: self._n] = self._cell_counts_buf[: self._n]
        self._centroids_buf = cent_new
        self._cell_counts_buf = cnt_new
        self._capacity = new_cap

    def add(
        self,
        fid: str,
        cells_flat: np.ndarray,
        *,
        centroid: tuple[float, float] | None = None,
        cell_count: int | None = None,
    ) -> None:
        """Append one node's footprint. Idempotent on duplicate fid.

        ``cells_flat`` is a 1-D array of flat cell ids (``r * W + c``).
        """
        if fid in self._fid_to_idx:
            return
        self._insert_row(fid, cells_flat, centroid=centroid, cell_count=cell_count)

    def add_batch(
        self,
        fids: list[str],
        cells_list: list[np.ndarray],
        centroids_arr: np.ndarray,
        cell_counts_arr: np.ndarray,
    ) -> None:
        """Vectorised batch insert.

        Replaces a K-row :meth:`add` loop + ``np.vstack`` with one
        capacity grow + one block assignment. Per-row ``astype`` and
        amortised-doubling ``_grow`` calls were ~1 s of unmeasured
        overhead on the cambridge 'building' workload (3363 fresh
        nodes); this collapses both into single C-level copies.

        Inputs:
          - ``fids``: K node ids, idempotent on duplicates (skipped).
          - ``cells_list``: K arrays of flat cell ids.
          - ``centroids_arr``: (K, 2) float32.
          - ``cell_counts_arr``: (K,) int64.
        """
        if len(fids) == 0:
            return
        # Filter out duplicate fids (idempotent semantics matching
        # :meth:`add`). Common case is no duplicates so we do a single
        # boolean pass.
        keep_mask = np.array([fid not in self._fid_to_idx for fid in fids], dtype=bool)
        if not keep_mask.all():
            keep_idx = np.flatnonzero(keep_mask)
            fids = [fids[i] for i in keep_idx.tolist()]
            cells_list = [cells_list[i] for i in keep_idx.tolist()]
            centroids_arr = centroids_arr[keep_idx]
            cell_counts_arr = cell_counts_arr[keep_idx]
        K = len(fids)
        if K == 0:
            return
        if len(cells_list) != K:
            raise ValueError(f"cells_list has {len(cells_list)} rows, expected {K}")
        # Grow capacity once if needed (replaces O(log K) doublings).
        needed = self._n + K
        if needed > self._capacity:
            self._grow(needed)
        sl = slice(self._n, self._n + K)
        for cells in cells_list:
            self._cell_index.add(self._check_cells(cells))
        self._centroids_buf[sl] = centroids_arr.astype(np.float32, copy=False)
        self._cell_counts_buf[sl] = cell_counts_arr.astype(np.int64, copy=False)
        for i, fid in enumerate(fids):
            self._fid_to_idx[fid] = self._n + i
        self.fids.extend(fids)
        self._n += K

    def replace(
        self,
        fid: str,
        cells_flat: np.ndarray,
        *,
        centroid: tuple[float, float] | None = None,
        cell_count: int | None = None,
    ) -> None:
        """Swap an existing node's footprint in place.

        Used by the tracked-upsert path when a detection's projected
        footprint shifts frame-to-frame. The row index stays stable so
        downstream ``_edge_columns`` src/dst arrays do not need a
        relocation pass; only the row's edges are re-emitted.
        """
        idx = self._fid_to_idx.get(fid)
        if idx is None:
            self._insert_row(fid, cells_flat, centroid=centroid, cell_count=cell_count)
            return
        cells, cell_count, centroid = self._row_fields(cells_flat, cell_count, centroid)
        self._cell_index.replace(idx, cells)
        self._centroids_buf[idx, 0] = float(centroid[0])
        self._centroids_buf[idx, 1] = float(centroid[1])
        self._cell_counts_buf[idx] = np.int64(cell_count)

    def _check_cells(self, cells_flat: np.ndarray) -> np.ndarray:
        """Coerce and bounds-check a flat cell-id array.

        The guard is load-bearing: this argument used to be a rasterised
        (H, W) mask, and a stale caller passing one would otherwise be
        reinterpreted as cell ids and silently corrupt the row.
        """
        cells = np.asarray(cells_flat)
        if cells.ndim != 1 or not np.issubdtype(cells.dtype, np.integer):
            raise ValueError(
                f"cells_flat must be a 1-D integer array of flat cell ids, "
                f"got ndim={cells.ndim} dtype={cells.dtype}"
            )
        if cells.size and (int(cells.min()) < 0 or int(cells.max()) >= self._hw):
            raise ValueError(
                f"cell id out of range for grid {(self.H, self.W)}: "
                f"[{int(cells.min())}, {int(cells.max())}] vs [0, {self._hw - 1}]"
            )
        return cells.astype(np.int32, copy=False)

    def _row_fields(
        self,
        cells_flat: np.ndarray,
        cell_count: int | None,
        centroid: tuple[float, float] | None,
    ) -> tuple[np.ndarray, int, tuple[float, float]]:
        """Check cells and derive ``(cells, cell_count, centroid)``.

        Every term is O(footprint). Nothing here touches the grid, which
        is what keeps a cumulative ingest linear in mapped area.
        """
        cells = self._check_cells(cells_flat)
        if cell_count is None:
            cell_count = int(np.unique(cells).size)
        if centroid is None:
            if cells.size == 0:
                centroid = (0.0, 0.0)
            else:
                r, c = np.divmod(np.unique(cells), self.W)
                centroid = (float(r.mean()), float(c.mean()))
        return cells, int(cell_count), centroid

    def _insert_row(
        self,
        fid: str,
        cells_flat: np.ndarray,
        *,
        centroid: tuple[float, float] | None,
        cell_count: int | None,
    ) -> None:
        cells, cell_count, centroid = self._row_fields(cells_flat, cell_count, centroid)
        if self._n >= self._capacity:
            self._grow(self._n + 1)
        idx = self._n
        self._fid_to_idx[fid] = idx
        self.fids.append(fid)
        self._cell_index.add(cells)
        self._centroids_buf[idx, 0] = float(centroid[0])
        self._centroids_buf[idx, 1] = float(centroid[1])
        self._cell_counts_buf[idx] = np.int64(cell_count)
        self._n += 1

    def overlap_with_cells(self, cells_flat: np.ndarray) -> np.ndarray:
        """Per-existing-node count of cells in common with ``cells_flat``."""
        if self._n == 0:
            return np.empty((0,), dtype=np.int32)
        return self._cell_index.overlap_counts(cells_flat, self._n)

    def overlap_with_batch(self, cells_list: list[np.ndarray]) -> np.ndarray:
        """``(K, n)`` cell-intersection counts for K probe footprints.

        Each probe is scored against its own grid neighbourhood, so cost
        tracks the probes' footprints rather than the cache row count.
        """
        out = np.zeros((len(cells_list), self._n), dtype=np.int32)
        for i, cells in enumerate(cells_list):
            out[i] = self.overlap_with_cells(cells)
        return out

    # ---- public mask-geometry API (used by runtime re-ID) --

    def cells_flat(self, idx: int) -> np.ndarray:
        """Sorted ``int32`` flat cell ids (``r * W + c``) for one row."""
        return self._cell_index.cells(idx)

    def row_mask_2d(self, idx: int) -> np.ndarray:
        """Materialise one row as an ``(H, W)`` bool mask.

        For the few readers that genuinely need a raster, the EDT
        distance helpers. Allocating one is O(grid), so callers that only
        need cell membership should read :meth:`cells_flat` instead.
        """
        mask = np.zeros(self._hw, dtype=bool)
        mask[self._cell_index.cells(idx)] = True
        return mask.reshape(self.H, self.W)

    def read_cells(self, fid: str) -> np.ndarray:
        """Return ``(N, 2) int32`` row/col cells for ``fid``.

        Raises ``KeyError`` if the fid is not in the cache.
        """
        idx = self._fid_to_idx.get(fid)
        if idx is None:
            raise KeyError(fid)
        rows, cols = np.divmod(self._cell_index.cells(idx), self.W)
        return np.stack(
            [rows.astype(np.int32, copy=False), cols.astype(np.int32, copy=False)],
            axis=1,
        )

    def iou(self, fid_a: str, fid_b: str) -> float:
        """Intersection-over-union of two cached masks; 0.0 if either is unknown."""
        ia = self._fid_to_idx.get(fid_a)
        ib = self._fid_to_idx.get(fid_b)
        if ia is None or ib is None:
            return 0.0
        inter = int(
            np.intersect1d(
                self._cell_index.cells(ia),
                self._cell_index.cells(ib),
                assume_unique=True,
            ).size
        )
        if inter == 0:
            return 0.0
        ca = int(self._cell_counts_buf[ia])
        cb = int(self._cell_counts_buf[ib])
        union = ca + cb - inter
        if union <= 0:
            return 0.0
        return float(inter) / float(union)

    def iou_against_cells(self, cells_flat: np.ndarray) -> np.ndarray:
        """Per-cached-row IoU against an arbitrary footprint.

        Returns ``(n,) float32`` indexed by insertion order (``self.fids``).
        Empty cache returns shape ``(0,)``. The caller filters by class via
        ``self._fid_to_idx``.
        """
        if self._n == 0:
            return np.empty((0,), dtype=np.float32)
        probe = np.unique(np.asarray(cells_flat, dtype=np.int32))
        inter = self._cell_index.overlap_counts(probe, self._n)
        new_count = int(probe.size)
        cached_counts = self.cell_counts.astype(np.int64, copy=False)
        union = cached_counts + np.int64(new_count) - inter.astype(np.int64, copy=False)
        out = np.zeros(self._n, dtype=np.float32)
        nz = union > 0
        out[nz] = (inter[nz].astype(np.float32) / union[nz].astype(np.float32)).astype(
            np.float32
        )
        return out

    def nearest_cell_distance_m(self, fid_a: str, fid_b: str) -> float:
        """Mask-to-mask nearest-cell distance in metres (EDT-based).

        Returns ``0.0`` when the masks overlap. Caches results per frame in
        a sorted-key dict; call :meth:`clear_pair_cache` once per pump to
        invalidate.
        """
        if fid_a == fid_b:
            return 0.0
        ia = self._fid_to_idx.get(fid_a)
        ib = self._fid_to_idx.get(fid_b)
        if ia is None or ib is None:
            return float("inf")
        key = (fid_a, fid_b) if fid_a < fid_b else (fid_b, fid_a)
        cached = self._pair_distance_cache.get(key)
        if cached is not None:
            return cached
        mask_a = self.row_mask_2d(ia)
        mask_b = self.row_mask_2d(ib)
        # Quick disjoint check; overlap means distance 0.
        if bool(np.any(mask_a & mask_b)):
            self._pair_distance_cache[key] = 0.0
            return 0.0
        d_cells = _mask_to_mask_distance_cells(mask_a, mask_b)
        d_m = float(d_cells) * float(self.cell_size_m)
        self._pair_distance_cache[key] = d_m
        return d_m

    def nearest_cell_distance_to_cells_m(self, fid: str, cells: np.ndarray) -> float:
        """EDT-based nearest distance from ``fid``'s mask to a set of grid cells.

        ``cells`` is an ``(N, 2) int32`` array of (row, col) positions. Out-of-
        bounds entries are silently dropped. Returns ``0.0`` when any input
        cell falls inside the fid's mask, ``inf`` when the cache is empty,
        and the EDT minimum * cell_size_m otherwise.
        """
        idx = self._fid_to_idx.get(fid)
        if idx is None or cells.size == 0:
            return float("inf")
        cells_arr = np.asarray(cells, dtype=np.int64).reshape(-1, 2)
        in_bounds = (
            (cells_arr[:, 0] >= 0)
            & (cells_arr[:, 0] < self.H)
            & (cells_arr[:, 1] >= 0)
            & (cells_arr[:, 1] < self.W)
        )
        cells_arr = cells_arr[in_bounds]
        if cells_arr.shape[0] == 0:
            return float("inf")
        mask = self.row_mask_2d(idx)
        if bool(np.any(mask[cells_arr[:, 0], cells_arr[:, 1]])):
            return 0.0
        # Build the peer-cells mask and run the shared EDT helper. Cheaper
        # than instantiating a dense N x 2 boolean indexer at city scale.
        peer = np.zeros((self.H, self.W), dtype=bool)
        peer[cells_arr[:, 0], cells_arr[:, 1]] = True
        d_cells = _mask_to_mask_distance_cells(mask, peer)
        return float(d_cells) * float(self.cell_size_m)

    def long_short_extent_m(self, fid: str) -> tuple[float, float]:
        """Long-side × short-side extent of the cached mask, in metres.

        Computed from the principal-axis bounding rectangle of the cells.
        Cached per fid; :meth:`replace` evicts entries whose mask changed.
        """
        cached = self._extent_cache.get(fid)
        if cached is not None:
            return cached
        idx = self._fid_to_idx.get(fid)
        if idx is None:
            return (0.0, 0.0)
        cells = self.read_cells(fid)
        if cells.shape[0] == 0:
            value = (0.0, 0.0)
            self._extent_cache[fid] = value
            return value
        pts = cells.astype(np.float64, copy=False)
        mean = pts.mean(axis=0)
        centred = pts - mean
        cov = np.cov(centred, rowvar=False)
        if cov.shape == ():  # 1-cell mask
            value = (float(self.cell_size_m), float(self.cell_size_m))
            self._extent_cache[fid] = value
            return value
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1]
        axes = eigvecs[:, order]
        projected = centred @ axes
        spans = projected.ptp(axis=0) + 1.0  # inclusive cell extent
        long_m = float(spans[0] * self.cell_size_m)
        short_m = float(spans[1] * self.cell_size_m)
        if short_m > long_m:
            long_m, short_m = short_m, long_m
        value = (long_m, short_m)
        self._extent_cache[fid] = value
        return value

    def release_device_memory(self) -> None:
        """Return any pooled CuPy blocks this cache's queries allocated.

        Cache state is host-side, so there is nothing of the cache itself
        to evict. The EDT distance helpers do allocate on the device, and
        a long-lived multi-session server wants those blocks back rather
        than held by the pool. A no-op when CuPy is unavailable.
        """
        try:
            import cupy as cp
        except Exception:  # noqa: BLE001 (GPU optional)
            return
        cp.get_default_memory_pool().free_all_blocks()

    def clear_pair_cache(self) -> None:
        """Invalidate the per-frame EDT pair cache.

        Called once per runtime pump so detected-row mutations during the
        frame don't return stale distances next frame.
        """
        self._pair_distance_cache.clear()


def _mask_to_mask_distance_cells(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Compute min-over-b of EDT(~A) sampled at b's cells, in cell units."""
    try:
        import cupy as cp
        from cupyx.scipy.ndimage import distance_transform_edt as _cupy_edt

        cp.cuda.runtime.getDeviceCount()
        mask_a_g = cp.asarray(~mask_a)
        edt_g = _cupy_edt(mask_a_g)
        mask_b_g = cp.asarray(mask_b)
        sampled = edt_g[mask_b_g]
        if sampled.size == 0:
            return float("inf")
        return float(cp.asnumpy(sampled.min()))
    except Exception:
        from scipy.ndimage import distance_transform_edt as _cpu_edt

        edt = _cpu_edt(~mask_a)
        if isinstance(edt, tuple):
            edt = edt[0]
        sampled = edt[mask_b]  # type: ignore[index]
        if sampled.size == 0:
            return float("inf")
        return float(sampled.min())


def _cells_from_features(features: dict) -> dict[str, list[list[int]]]:
    """Flatten a features dict (class -> list of feature dicts) to a
    fid -> cells mapping.
    """
    from worlds.sws.graph.builder import _NON_FEATURE_KEYS, _get_cells

    out: dict[str, list[list[int]]] = {}
    for class_name, feats in features.items():
        if class_name in _NON_FEATURE_KEYS or not isinstance(feats, list):
            continue
        for i, feat in enumerate(feats):
            if not isinstance(feat, dict):
                continue
            cells = _get_cells(feat)
            if cells:
                out[f"{class_name}_{i}"] = cells
    return out


def mask_from_node(
    node: MapObject,
    grid_shape: tuple[int, int],
    *,
    cells_hint: list[list[int]] | None = None,
) -> np.ndarray:
    """Materialise a (H, W) bool mask for a node.

    Priority order: explicit ``cells_hint`` (from a ``features.json``
    sidecar) → ``node.cells`` (set by ``_detection_to_mapobject`` for
    detected nodes whose perception adapter stamped ``tile_cells``) →
    bbox fallback. The bbox path is a conservative convex-hull
    approximation used when a node carries only a bbox and no cells;
    it prevents a hard crash mid-flight when cell geometry is absent.

    Vectorised: cells become a single ``np.asarray`` + bounds mask +
    one fancy-indexed assignment.
    """
    H, W = grid_shape
    mask = np.zeros((H, W), dtype=bool)
    cells_src: object | None = cells_hint
    if cells_src is None:
        cells_src = node.cells
    if cells_src is not None and not isinstance(cells_src, (list, tuple, np.ndarray)):
        cells_src = None
    if cells_src is not None and (
        (isinstance(cells_src, np.ndarray) and cells_src.size)
        or (not isinstance(cells_src, np.ndarray) and len(cells_src))
    ):
        cells_arr = np.asarray(cells_src, dtype=np.int64).reshape(-1, 2)
        rs = cells_arr[:, 0]
        cs = cells_arr[:, 1]
        valid = (rs >= 0) & (rs < H) & (cs >= 0) & (cs < W)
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


def cells_from_source(
    cells_src: object | None,
    bbox: tuple[int, int, int, int],
    grid_shape: tuple[int, int],
) -> np.ndarray:
    """Sorted flat cell ids from a cell list, or a filled bbox if it is empty.

    The clipping, dedupe and ordering match what ``np.flatnonzero`` of the
    equivalent rasterised mask returns, so this is a drop-in for
    rasterise-then-scan that never allocates or walks the grid. Callers
    choose their own cell source; this only decides cells-or-bbox.
    """
    H, W = grid_shape
    if cells_src is not None and not isinstance(cells_src, (list, tuple, np.ndarray)):
        cells_src = None
    if cells_src is not None and (
        (isinstance(cells_src, np.ndarray) and cells_src.size)
        or (not isinstance(cells_src, np.ndarray) and len(cells_src))
    ):
        cells_arr = np.asarray(cells_src, dtype=np.int64).reshape(-1, 2)
        rs = cells_arr[:, 0]
        cs = cells_arr[:, 1]
        valid = (rs >= 0) & (rs < H) & (cs >= 0) & (cs < W)
        return np.unique((rs[valid] * W + cs[valid]).astype(np.int32))
    r0, c0, r1, c1 = bbox
    r0 = max(0, int(r0))
    c0 = max(0, int(c0))
    r1 = min(H - 1, int(r1))
    c1 = min(W - 1, int(c1))
    if r1 >= r0 and c1 >= c0:
        rr, cc = np.meshgrid(
            np.arange(r0, r1 + 1), np.arange(c0, c1 + 1), indexing="ij"
        )
        # Row-major order over a rectangle is already sorted and unique.
        return (rr * W + cc).ravel().astype(np.int32)
    return np.empty((0,), dtype=np.int32)


def cells_for_node(
    node: MapObject,
    grid_shape: tuple[int, int],
    *,
    cells_hint: list[list[int]] | None = None,
) -> np.ndarray:
    """Sorted flat cell ids for a node, the cell-list form of a node mask.

    Same priority order as :func:`mask_from_node`: explicit
    ``cells_hint``, then ``node.cells``, then a filled-bbox fallback.
    Returns exactly what ``np.flatnonzero`` of that function's output
    would return.
    """
    cells_src = cells_hint if cells_hint is not None else node.cells
    return cells_from_source(cells_src, node.bbox, grid_shape)


def infer_grid_shape(graph: ObjectGraph) -> tuple[int, int]:
    """Best-effort grid shape from the graph's node bboxes.

    Used only when a caller hasn't explicitly passed ``grid_shape``. Takes
    the maximum row/col across all node bboxes and adds one-cell padding so
    the dilated masks fit.
    """
    if not graph.nodes:
        return (1, 1)
    max_r = 0
    max_c = 0
    for node in graph.nodes.values():
        _, _, r1, c1 = node.bbox
        if int(r1) > max_r:
            max_r = int(r1)
        if int(c1) > max_c:
            max_c = int(c1)
    return (max_r + 2, max_c + 2)


def build_mask_cache(
    graph: ObjectGraph,
    grid_shape: tuple[int, int],
    *,
    features: dict | None = None,
) -> MaskCache:
    """Populate a ``MaskCache`` from an ``ObjectGraph``'s current nodes.

    ``features`` is the per-tile features dict (as passed to
    ``build_object_graph``). When present we use the exact cell list per
    feature; otherwise we fall back to filled-bbox masks.
    """
    cells_by_fid = _cells_from_features(features) if features else {}
    cache = MaskCache(
        grid_shape,
        cell_size_m=float(graph.cell_size_m),
        initial_capacity=max(64, len(graph.nodes)),
    )
    for fid, node in graph.nodes.items():
        cache.add(
            fid,
            cells_for_node(node, grid_shape, cells_hint=cells_by_fid.get(fid)),
            centroid=(float(node.centroid[0]), float(node.centroid[1])),
            cell_count=int(node.cell_count),
        )
    return cache


def attach_mask_cache(
    graph: ObjectGraph,
    grid_shape: tuple[int, int],
    *,
    features: dict | None = None,
) -> MaskCache:
    """Build and stash a ``MaskCache`` on ``graph._mask_cache``.

    ``ObjectGraph`` is a dataclass without this field; we stash on
    ``graph.__dict__`` to stay out of the type schema (consumers that don't
    touch the cache continue to see the graph unchanged).
    """
    cache = build_mask_cache(graph, grid_shape, features=features)
    graph.__dict__["_mask_cache"] = cache
    return cache


def get_mask_cache(graph: ObjectGraph) -> MaskCache | None:
    """Read the stashed mask cache, or ``None`` if none was attached."""
    return graph.__dict__.get("_mask_cache")


# ---------------------------------------------------------------------------
# Sidecar persistence
# ---------------------------------------------------------------------------
# An episode ends with a MaskCache holding every prebake mask plus every
# runtime detected-node mask. Rebuilding that from scratch at session start
# takes ~400 ms on birmingham_block_0; persisting it cuts startup latency and
# lets successive runs reuse the accumulated detection history.
#
# Schema guard: every sidecar carries ``schema_version``, ``grid_shape``, a
# SHA of ``_DILATION_STRUCT``, and a SHA of the loaded graph's ``fid`` list. On
# load, any mismatch warns and the caller falls back to the in-process rebuild.

SCHEMA_VERSION = 2


def _dilation_struct_hash() -> str:
    return hashlib.sha256(_DILATION_STRUCT.tobytes()).hexdigest()


def _graph_fid_hash(fids: list[str]) -> str:
    return hashlib.sha256("|".join(fids).encode("utf-8")).hexdigest()


def _sidecar_path(path_stem: str) -> str:
    return f"{path_stem}_mask_cache.npz"


def save_mask_cache(path_stem: str, cache: MaskCache) -> str:
    """Write ``cache`` to ``{path_stem}_mask_cache.npz`` with schema guards.

    Trims to the logical row count (``cache._n``); the capacity buffer's
    trailing rows never land on disk.
    """
    path = _sidecar_path(path_stem)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fids_arr = np.array(cache.fids, dtype=object)
    rows = [cache.cells_flat(i) for i in range(cache._n)]
    cells_data = (
        np.concatenate(rows) if rows else np.empty((0,), dtype=np.int32)
    ).astype(np.int32, copy=False)
    cells_indptr = np.zeros(len(rows) + 1, dtype=np.int64)
    cells_indptr[1:] = np.cumsum([r.size for r in rows], dtype=np.int64)
    np.savez_compressed(
        path,
        schema_version=np.int32(SCHEMA_VERSION),
        grid_shape=np.array([cache.grid_shape[0], cache.grid_shape[1]], dtype=np.int32),
        dilation_struct_hash=np.str_(_dilation_struct_hash()),
        graph_fid_hash=np.str_(_graph_fid_hash(cache.fids)),
        cells=cells_data,
        cells_indptr=cells_indptr,
        centroids=cache.centroids,
        cell_counts=cache.cell_counts,
        fids=fids_arr,
    )
    return path


def load_mask_cache(
    path_stem: str,
    graph: ObjectGraph,
    *,
    expected_grid_shape: tuple[int, int] | None = None,
) -> MaskCache | None:
    """Load a co-located ``_mask_cache.npz`` sidecar if hashes match.

    ``graph`` is the freshly loaded graph; we validate that the sidecar's
    cached fid order matches the graph's current node set *before*
    attaching. Any schema_version / grid_shape / dilation_struct /
    graph_fid mismatch logs a warning and returns ``None`` so the caller
    falls back to rebuilding in-process.
    """
    path = _sidecar_path(path_stem)
    if not os.path.exists(path):
        return None

    try:
        data = np.load(path, allow_pickle=True)
    except Exception as e:
        log.warning("mask cache load failed (%s): %s", path, e)
        return None

    schema = int(data.get("schema_version", 0))
    if schema != SCHEMA_VERSION:
        log.warning(
            "mask cache %s schema_version=%d != %d; skipping sidecar",
            path,
            schema,
            SCHEMA_VERSION,
        )
        return None

    grid = tuple(int(v) for v in data["grid_shape"])
    if expected_grid_shape is not None and grid != expected_grid_shape:
        log.warning(
            "mask cache %s grid_shape=%s != %s; skipping sidecar",
            path,
            grid,
            expected_grid_shape,
        )
        return None

    saved_dilation = str(data["dilation_struct_hash"])
    if saved_dilation != _dilation_struct_hash():
        log.warning("mask cache %s dilation struct changed; rebuilding", path)
        return None

    saved_fids = [str(x) for x in data["fids"]]
    if _graph_fid_hash(saved_fids) != str(data["graph_fid_hash"]):
        log.warning("mask cache %s fid hash corrupt; skipping sidecar", path)
        return None

    # Validate the sidecar's fids against the loaded graph's prebake nodes.
    graph_prebake_fids = [
        fid
        for fid, node in graph.nodes.items()
        if getattr(node, "provenance", "prebaked") == "prebaked"
    ]
    # Sidecar carries prebake fids followed by detected fids (insertion
    # order). Prefix must match the graph's prebake set exactly.
    if saved_fids[: len(graph_prebake_fids)] != graph_prebake_fids:
        log.warning(
            "mask cache %s prebake fid prefix differs from graph; rebuilding",
            path,
        )
        return None

    cells_data = np.asarray(data["cells"], dtype=np.int32)
    cells_indptr = np.asarray(data["cells_indptr"], dtype=np.int64)
    centroids = np.asarray(data["centroids"], dtype=np.float32)
    cell_counts = np.asarray(data["cell_counts"], dtype=np.int64)
    if not (
        cells_indptr.shape[0] - 1
        == centroids.shape[0]
        == cell_counts.shape[0]
        == len(saved_fids)
    ):
        log.warning("mask cache %s row counts disagree; skipping sidecar", path)
        return None

    # Only restore rows whose fids exist in the freshly loaded graph.
    # Runtime-detected rows from a prior episode's sidecar are dropped;
    # the graph those were linked to isn't the one we just loaded, and
    # keeping them would cause fresh-track upserts to collide on
    # ``detected_N`` fids that aren't in ``graph.nodes``.
    node_set = set(graph.nodes.keys())
    kept_idx: list[int] = [i for i, fid in enumerate(saved_fids) if fid in node_set]
    n_kept = len(kept_idx)
    n_dropped = len(saved_fids) - n_kept
    if n_kept == 0:
        log.warning(
            "mask cache %s has no rows that match current graph nodes; "
            "rebuilding from scratch",
            path,
        )
        return None

    H, W = grid
    cache = MaskCache(
        grid_shape=(H, W),
        cell_size_m=float(graph.cell_size_m),
        initial_capacity=max(64, n_kept * 2),
    )
    for dst, src in enumerate(kept_idx):
        fid = saved_fids[src]
        cache._fid_to_idx[fid] = dst
        cache._cell_index.add(cells_data[cells_indptr[src] : cells_indptr[src + 1]])
        cache._centroids_buf[dst] = centroids[src]
        cache._cell_counts_buf[dst] = cell_counts[src]
    cache.fids = [saved_fids[i] for i in kept_idx]
    cache._n = n_kept
    graph.__dict__["_mask_cache"] = cache
    log.info(
        "mask cache loaded from %s (%d rows kept, %d dropped as non-graph)",
        path,
        n_kept,
        n_dropped,
    )
    return cache
