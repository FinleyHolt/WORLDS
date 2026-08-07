"""Sparse occupancy store for world-state footprints.

Object footprints are stored as sorted flat cell ids (``r * W + c``), one
array per row, with a coarse bucket index over the grid so a query
returns only the rows that can possibly touch a given footprint.

This is the representation the data already has: bakes ship cell lists
in their ``*_nodes.json`` sidecars and ``mask_from_node`` rasterises from
them. Storage here is O(occupied cells), which is O(area). The dense
``(N, H*W)`` uint8 form is O(area²): on the birmingham bake its 8,914
footprints occupy 286,587 cells total, 1.15 MB as int32 cell lists
against 3.92 GB dense.

Pure numpy on purpose. ``edge_ops`` requires CuPy at import; nothing
here does, so the store stays usable on hosts without a GPU.
"""

from __future__ import annotations

import numpy as np

# Cells per side of a bucket. 64 cells is 128 m on the 2 m CityNav grid,
# which holds ~80 objects at the measured 4,253 nodes/km². Bucket size
# trades registration cost (large footprints span more buckets) against
# candidate-set size. It does not affect output, only how many pairs the
# exact scorer has to reject.
TILE = 64


def dilate_cells(cells: np.ndarray, H: int, W: int) -> np.ndarray:
    """Flat cell ids of the 8-connected one-cell dilation of ``cells``.

    Matches ``binary_dilation(mask, np.ones((3, 3)))`` exactly. Clipping
    at the grid border only re-emits a cell that is already in the input
    set, so the clip introduces no spurious cell.
    """
    if cells.size == 0:
        return cells
    r, c = np.divmod(cells, W)
    rr = np.clip(np.stack((r - 1, r, r + 1)), 0, H - 1)  # (3, n)
    cc = np.clip(np.stack((c - 1, c, c + 1)), 0, W - 1)  # (3, n)
    return np.unique((rr[:, None, :] * W + cc[None, :, :]).ravel())


class CellIndex:
    """Footprint cell lists plus a bucket index, keyed by row index.

    Rows are addressed by the same insertion-order index the rest of the
    world state uses, so ids returned by :meth:`candidates` index
    straight into ``MaskCache.fids`` / ``centroids`` / ``cell_counts``.
    """

    def __init__(self, grid_shape: tuple[int, int], *, tile: int = TILE) -> None:
        self.H = int(grid_shape[0])
        self.W = int(grid_shape[1])
        self.tile = int(tile)
        self._tile_cols = (self.W + self.tile - 1) // self.tile
        self._cells: list[np.ndarray] = []
        self._buckets: dict[int, list[int]] = {}

    def __len__(self) -> int:
        return len(self._cells)

    def copy(self) -> "CellIndex":
        new = CellIndex((self.H, self.W), tile=self.tile)
        new._cells = list(self._cells)  # row arrays are never mutated in place
        new._buckets = {k: list(v) for k, v in self._buckets.items()}
        return new

    def cells(self, idx: int) -> np.ndarray:
        """Sorted flat cell ids of one row."""
        return self._cells[idx]

    def add(self, cells_flat: np.ndarray) -> int:
        """Append one row's occupied cells; returns its row index."""
        cells = np.unique(np.asarray(cells_flat, dtype=np.int32))
        idx = len(self._cells)
        self._cells.append(cells)
        self._register(idx, cells)
        return idx

    def replace(self, idx: int, cells_flat: np.ndarray) -> None:
        """Rebind row ``idx`` to a new footprint."""
        cells = np.unique(np.asarray(cells_flat, dtype=np.int32))
        self._cells[idx] = cells
        # ponytail: bucket entries for the row's previous footprint are
        # left behind rather than unregistered. A stale entry only ever
        # widens a candidate set, and the exact scorer rejects it, so
        # output is unaffected; the cost is a slow bucket-list leak under
        # repeated replaces of the same row. Unregister on replace if a
        # long session's bucket lists start dominating query time.
        self._register(idx, cells)

    def rebuild(self, cells_per_row: list[np.ndarray]) -> None:
        """Discard all rows and re-register ``cells_per_row`` in order.

        Used when row indices are renumbered, which invalidates every
        bucket entry at once.
        """
        self._cells = []
        self._buckets = {}
        for cells in cells_per_row:
            self.add(cells)

    def _register(self, idx: int, cells: np.ndarray) -> None:
        if cells.size == 0:
            return
        r, c = np.divmod(cells, self.W)
        bucket_ids = (r // self.tile) * self._tile_cols + (c // self.tile)
        for b in np.unique(bucket_ids):
            self._buckets.setdefault(int(b), []).append(idx)

    def candidates(self, cells: np.ndarray) -> np.ndarray:
        """Row ids that could lie within one cell of ``cells``.

        A superset: every row whose footprint touches the dilation of
        ``cells`` shares a bucket with it, so nothing adjacent is missed.
        Rows that merely share a bucket are rejected later by the exact
        cell-level scorer.
        """
        if cells.size == 0 or not self._buckets:
            return np.empty((0,), dtype=np.int64)
        r, c = np.divmod(cells, self.W)
        rt = np.clip(np.stack((r - 1, r, r + 1)), 0, self.H - 1) // self.tile
        ct = np.clip(np.stack((c - 1, c, c + 1)), 0, self.W - 1) // self.tile
        ids = np.unique((rt[:, None, :] * self._tile_cols + ct[None, :, :]).ravel())
        hits = [self._buckets[b] for b in ids.tolist() if b in self._buckets]
        if not hits:
            return np.empty((0,), dtype=np.int64)
        return np.unique(np.concatenate([np.asarray(h, dtype=np.int64) for h in hits]))

    def score(self, cells: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact ``(rows, overlap, adjacency)`` for a footprint.

        ``overlap[i]`` is ``|cells ∩ cells(rows[i])|`` and ``adjacency[i]``
        is ``|dilate(cells) ∩ cells(rows[i])|``. Rows not returned score
        zero on both, so the caller can scatter into a full-length array.

        Scoring happens inside a window sized to the dilated footprint
        rather than over the whole grid, so cost is set by the number of
        candidate cells and does not grow with the mapped area.
        """
        empty = np.empty((0,), dtype=np.int64)
        zeros = np.empty((0,), dtype=np.int32)
        if cells.size == 0:
            return empty, zeros, zeros
        cand = self.candidates(cells)
        if cand.size == 0:
            return empty, zeros, zeros

        dcells = dilate_cells(cells, self.H, self.W)
        dr, dc = np.divmod(dcells, self.W)
        rmin, rmax = int(dr.min()), int(dr.max())
        cmin, cmax = int(dc.min()), int(dc.max())
        ww = cmax - cmin + 1

        lut_dil = np.zeros((rmax - rmin + 1) * ww, dtype=bool)
        lut_dil[(dr - rmin) * ww + (dc - cmin)] = True
        lut_own = np.zeros_like(lut_dil)
        own_r, own_c = np.divmod(cells, self.W)
        lut_own[(own_r - rmin) * ww + (own_c - cmin)] = True

        n = int(cand.size)
        parts = [self._cells[int(j)] for j in cand]
        lens = np.fromiter((p.size for p in parts), dtype=np.int64, count=n)
        flat = np.concatenate(parts) if n > 1 else parts[0]
        owner = np.repeat(np.arange(n, dtype=np.int64), lens)

        fr, fc = np.divmod(flat, self.W)
        inw = (fr >= rmin) & (fr <= rmax) & (fc >= cmin) & (fc <= cmax)
        loc = (fr[inw] - rmin) * ww + (fc[inw] - cmin)
        ow = owner[inw]

        overlap = np.bincount(ow[lut_own[loc]], minlength=n).astype(np.int32)
        adjacency = np.bincount(ow[lut_dil[loc]], minlength=n).astype(np.int32)
        return cand, overlap, adjacency

    def overlap_counts(self, cells: np.ndarray, n_rows: int) -> np.ndarray:
        """``(n_rows,) int32`` cell-intersection count against every row."""
        out = np.zeros(n_rows, dtype=np.int32)
        rows, overlap, _ = self.score(np.asarray(cells, dtype=np.int32))
        if rows.size:
            keep = rows < n_rows
            out[rows[keep]] = overlap[keep]
        return out

    def iou_pairs(
        self, rows: np.ndarray, cell_counts: np.ndarray, *, threshold: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Pairs within ``rows`` whose mask-IoU exceeds ``threshold``.

        ``rows`` are row ids; ``cell_counts`` is the full row-space count
        array. Returns ``(pair_i, pair_j, ious)`` as positions *within*
        ``rows`` with ``pair_i < pair_j``, matching what the dense
        pairwise-IoU kernel returned for a pre-sliced subset.

        IoU is ``inter / (ca + cb - inter)`` evaluated in float32, and
        the threshold comparison is strict, both as the dense kernel had
        them.
        """
        rows = np.asarray(rows, dtype=np.int64).reshape(-1)
        pos_of = {int(r): p for p, r in enumerate(rows.tolist())}
        out_i: list[np.ndarray] = []
        out_j: list[np.ndarray] = []
        out_v: list[np.ndarray] = []
        thr = np.float32(threshold)

        for p, a in enumerate(rows.tolist()):
            cand, overlap, _ = self.score(self._cells[int(a)])
            if cand.size == 0:
                continue
            # Keep only later members of ``rows``, which gives i < j and
            # visits each unordered pair once.
            peer_pos = np.array(
                [pos_of.get(int(c), -1) for c in cand.tolist()], dtype=np.int64
            )
            keep = (peer_pos > p) & (overlap > 0)
            if not np.any(keep):
                continue
            peer_pos = peer_pos[keep]
            inter = overlap[keep].astype(np.int64)
            union = (
                np.int64(cell_counts[int(a)]) + cell_counts[cand[keep]].astype(np.int64)
            ) - inter
            iou = inter.astype(np.float32) / np.maximum(union, 1).astype(np.float32)
            high = (union > 0) & (iou > thr)
            if not np.any(high):
                continue
            out_i.append(np.full(int(high.sum()), p, dtype=np.int64))
            out_j.append(peer_pos[high])
            out_v.append(iou[high])

        if not out_i:
            empty = np.empty((0,), dtype=np.int64)
            return empty, empty.copy(), np.empty((0,), dtype=np.float32)
        return (
            np.concatenate(out_i),
            np.concatenate(out_j),
            np.concatenate(out_v),
        )
