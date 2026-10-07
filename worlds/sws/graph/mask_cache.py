"""Per-graph footprint cache the runtime relation update scores against.

Every node's occupied cells, in a :class:`~worlds.sws.graph.cell_index.CellIndex`.
The bake writes the prior's cache as a sidecar (:func:`save_mask_cache`); an
episode loads it (:func:`load_mask_cache`) or builds it from the features'
cells, falling back to a node's bounding box (:func:`attach_mask_cache`).
"""

from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path

import numpy as np

from worlds.sws.graph.cell_index import DILATION_STRUCT, CellIndex
from worlds.sws.graph.model import MapObject, ObjectGraph

log = logging.getLogger("mask_cache")


_INITIAL_CAPACITY = 64


class MaskCache:
    """The occupied cells of every node in an ``ObjectGraph``, by insertion
    order: ``_cell_index`` (the cells), ``centroids`` ((N, 2) float32
    row/col) and ``cell_counts`` ((N,) int64), the last two views into
    growable buffers.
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
        self._cell_index = CellIndex(self.grid_shape)
        # Per-fid long/short extent; :meth:`replace` evicts.
        self._extent_cache: dict[str, tuple[float, float]] = {}

    def __len__(self) -> int:
        return len(self.fids)

    def __contains__(self, fid: str) -> bool:
        return fid in self._fid_to_idx

    # ---- public views (slices into the capacity buffers) ------------------

    @property
    def centroids(self) -> np.ndarray:
        return self._centroids_buf[: self._n]

    @property
    def cell_counts(self) -> np.ndarray:
        return self._cell_counts_buf[: self._n]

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
        centroid: tuple[float, float],
        cell_count: int,
    ) -> None:
        """Append one node's flat cell ids (``r * W + c``); a no-op for a known fid."""
        if fid in self._fid_to_idx:
            return
        cells = self._check_cells(cells_flat)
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

    def replace(
        self,
        fid: str,
        cells_flat: np.ndarray,
        *,
        centroid: tuple[float, float],
        cell_count: int,
    ) -> None:
        """Swap an existing node's footprint in place; the row index is kept."""
        idx = self._fid_to_idx[fid]
        cells = self._check_cells(cells_flat)
        self._extent_cache.pop(fid, None)
        self._cell_index.replace(idx, cells)
        self._centroids_buf[idx, 0] = float(centroid[0])
        self._centroids_buf[idx, 1] = float(centroid[1])
        self._cell_counts_buf[idx] = np.int64(cell_count)

    def _check_cells(self, cells_flat: np.ndarray) -> np.ndarray:
        """Coerce and bounds-check a flat cell-id array (a rasterised (H, W)
        mask passed by mistake would otherwise read as cell ids)."""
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

    # ---- mask geometry --------------------------------------------------

    def cells_flat(self, idx: int) -> np.ndarray:
        """Sorted ``int32`` flat cell ids (``r * W + c``) for one row."""
        return self._cell_index.cells(idx)

    def read_cells(self, fid: str) -> np.ndarray:
        """``(N, 2) int32`` row/col cells for ``fid``; ``KeyError`` if absent."""
        idx = self._fid_to_idx.get(fid)
        if idx is None:
            raise KeyError(fid)
        rows, cols = np.divmod(self._cell_index.cells(idx), self.W)
        return np.stack(
            [rows.astype(np.int32, copy=False), cols.astype(np.int32, copy=False)],
            axis=1,
        )

    def iou_against_cells(self, cells_flat: np.ndarray) -> np.ndarray:
        """``(n,) float32`` IoU of every cached row (``self.fids`` order)
        against a footprint."""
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

    def long_short_extent_m(self, fid: str) -> tuple[float, float]:
        """Long and short side, in metres, of the cells' principal-axis
        bounding rectangle."""
        cached = self._extent_cache.get(fid)
        if cached is not None:
            return cached
        idx = self._fid_to_idx.get(fid)
        if idx is None:
            return (0.0, 0.0)
        cells = self.read_cells(fid)
        if cells.shape[0] <= 1:  # no cell, or one (whose covariance is NaN)
            side = float(self.cell_size_m) * cells.shape[0]
            value = (side, side)
            self._extent_cache[fid] = value
            return value
        pts = cells.astype(np.float64, copy=False)
        mean = pts.mean(axis=0)
        centred = pts - mean
        cov = np.cov(centred, rowvar=False)
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1]
        axes = eigvecs[:, order]
        projected = centred @ axes
        spans = np.ptp(projected, axis=0) + 1.0  # inclusive cell extent
        long_m = float(spans[0] * self.cell_size_m)
        short_m = float(spans[1] * self.cell_size_m)
        if short_m > long_m:
            long_m, short_m = short_m, long_m
        value = (long_m, short_m)
        self._extent_cache[fid] = value
        return value


def _cells_from_features(features: dict) -> dict[str, list[list[int]]]:
    """Flatten a features dict (class -> list of feature dicts) to fid -> cells."""
    from worlds.sws.graph.builder import NON_FEATURE_KEYS, _get_cells

    out: dict[str, list[list[int]]] = {}
    for class_name, feats in features.items():
        if class_name in NON_FEATURE_KEYS or not isinstance(feats, list):
            continue
        for i, feat in enumerate(feats):
            if not isinstance(feat, dict):
                continue
            cells = _get_cells(feat)
            if cells:
                out[f"{class_name}_{i}"] = cells
    return out


def cells_from_source(
    cells_src: object | None,
    bbox: tuple[int, int, int, int],
    grid_shape: tuple[int, int],
) -> np.ndarray:
    """Sorted flat cell ids from a cell list, or a filled bbox if it is empty:
    what ``np.flatnonzero`` of the rasterised mask returns, without the grid."""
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
    """Sorted flat cell ids for a node: ``cells_hint``, else ``node.cells``,
    else its filled bbox."""
    cells_src = cells_hint if cells_hint is not None else node.cells
    return cells_from_source(cells_src, node.bbox, grid_shape)


def build_mask_cache(
    graph: ObjectGraph,
    grid_shape: tuple[int, int],
    *,
    features: dict | None = None,
) -> MaskCache:
    """Populate a ``MaskCache`` from an ``ObjectGraph``'s current nodes, with
    cell lists from ``features`` (the tile's features dict) where present."""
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
    """Build a ``MaskCache`` and stash it in ``graph.__dict__["_mask_cache"]``."""
    cache = build_mask_cache(graph, grid_shape, features=features)
    graph.__dict__["_mask_cache"] = cache
    return cache


def get_mask_cache(graph: ObjectGraph) -> MaskCache | None:
    """Read the stashed mask cache, or ``None`` if none was attached."""
    return graph.__dict__.get("_mask_cache")


# ---------------------------------------------------------------------------
# Sidecar persistence
# ---------------------------------------------------------------------------
# Loading saves ~400 ms of rebuild on birmingham_block_0. Every sidecar
# carries ``schema_version``, ``grid_shape``, a SHA of ``DILATION_STRUCT`` and
# a SHA of the graph's fid list; any mismatch on load warns and returns None.

SCHEMA_VERSION = 2


def _dilation_struct_hash() -> str:
    return hashlib.sha256(DILATION_STRUCT.tobytes()).hexdigest()


def _graph_fid_hash(fids: list[str]) -> str:
    return hashlib.sha256("|".join(fids).encode("utf-8")).hexdigest()


def _sidecar_path(path_stem: str) -> str:
    return f"{path_stem}_mask_cache.npz"


def save_mask_cache(path_stem: str, cache: MaskCache) -> str:
    """Write ``cache`` to ``{path_stem}_mask_cache.npz`` with schema guards."""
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
    expected_grid_shape: tuple[int, int],
) -> MaskCache | None:
    """Load and attach the ``_mask_cache.npz`` sidecar when every guard
    matches and its fids are ``graph``'s nodes in order; else warn and
    return ``None``."""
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
    if grid != expected_grid_shape:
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

    if saved_fids != list(graph.nodes):
        log.warning("mask cache %s fids differ from the graph's nodes; rebuilding", path)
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

    n = len(saved_fids)
    H, W = grid
    cache = MaskCache(
        grid_shape=(H, W),
        cell_size_m=float(graph.cell_size_m),
        initial_capacity=max(64, n * 2),
    )
    for i, fid in enumerate(saved_fids):
        cache._fid_to_idx[fid] = i
        cache._cell_index.add(cells_data[cells_indptr[i] : cells_indptr[i + 1]])
        cache._centroids_buf[i] = centroids[i]
        cache._cell_counts_buf[i] = cell_counts[i]
    cache.fids = saved_fids
    cache._n = n
    graph.__dict__["_mask_cache"] = cache
    log.info("mask cache loaded from %s (%d rows)", path, n)
    return cache
