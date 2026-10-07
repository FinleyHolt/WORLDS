"""Sparse occupancy store for world-state footprints.

Object footprints are stored as sorted flat cell ids (``r * W + c``), one
array per row, with a coarse bucket index over the grid so a query returns
only the rows that can touch a given footprint. Storage is O(occupied cells):
on the birmingham bake, 1.15 MB against 3.92 GB for a dense ``(N, H*W)`` mask.

``DILATION_STRUCT`` is what "adjacent" means for the bake and the runtime
alike (:func:`dilate_cells`); the mask-cache sidecar's guard hashes it.
"""

from __future__ import annotations

import numpy as np

#: The one-cell, 8-connected dilation an ``adjacent`` relation is measured by.
DILATION_STRUCT = np.ones((3, 3), dtype=bool)
# Its (row, col) offsets about the centre cell.
_DILATION_OFFSETS = np.argwhere(DILATION_STRUCT) - np.array(DILATION_STRUCT.shape) // 2

# Cells per bucket side (128 m on the 2 m CityNav grid). Affects speed only,
# never output.
TILE = 64


def dilate_cells(cells: np.ndarray, H: int, W: int) -> np.ndarray:
    """Flat cell ids of the dilation of ``cells`` by ``DILATION_STRUCT``,
    equal to ``binary_dilation`` (clipping at the border adds no cell the
    3x3 block does not already hold)."""
    if cells.size == 0:
        return cells
    r, c = np.divmod(cells, W)
    rr = np.clip(r[None, :] + _DILATION_OFFSETS[:, :1], 0, H - 1)  # (k, n)
    cc = np.clip(c[None, :] + _DILATION_OFFSETS[:, 1:], 0, W - 1)  # (k, n)
    return np.unique((rr * W + cc).ravel())


class CellIndex:
    """Footprint cell lists plus a bucket index, keyed by the insertion-order
    row index ``MaskCache.fids`` / ``centroids`` / ``cell_counts`` share."""

    def __init__(self, grid_shape: tuple[int, int], *, tile: int = TILE) -> None:
        self.H = int(grid_shape[0])
        self.W = int(grid_shape[1])
        self.tile = int(tile)
        self._tile_cols = (self.W + self.tile - 1) // self.tile
        self._cells: list[np.ndarray] = []
        self._buckets: dict[int, list[int]] = {}

    def __len__(self) -> int:
        return len(self._cells)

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
        # The previous footprint's bucket entries stay: a stale entry only
        # widens a candidate set, which the exact scorer rejects.
        self._register(idx, cells)

    def _register(self, idx: int, cells: np.ndarray) -> None:
        if cells.size == 0:
            return
        r, c = np.divmod(cells, self.W)
        bucket_ids = (r // self.tile) * self._tile_cols + (c // self.tile)
        for b in np.unique(bucket_ids):
            self._buckets.setdefault(int(b), []).append(idx)

    def candidates(self, cells: np.ndarray) -> np.ndarray:
        """Row ids sharing a bucket with the dilation of ``cells``: a superset
        of the rows that touch it."""
        if cells.size == 0 or not self._buckets:
            return np.empty((0,), dtype=np.int64)
        r, c = np.divmod(cells, self.W)
        rt = np.clip(r[None, :] + _DILATION_OFFSETS[:, :1], 0, self.H - 1) // self.tile
        ct = np.clip(c[None, :] + _DILATION_OFFSETS[:, 1:], 0, self.W - 1) // self.tile
        ids = np.unique((rt * self._tile_cols + ct).ravel())
        hits = [self._buckets[b] for b in ids.tolist() if b in self._buckets]
        if not hits:
            return np.empty((0,), dtype=np.int64)
        return np.unique(np.concatenate([np.asarray(h, dtype=np.int64) for h in hits]))

    def score(self, cells: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact ``(rows, overlap, adjacency)`` for a footprint.

        ``overlap[i]`` is ``|cells ∩ cells(rows[i])|`` and ``adjacency[i]``
        is ``|dilate(cells) ∩ cells(rows[i])|``; rows not returned score zero.
        Scored in a window around the dilated footprint, not the whole grid.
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
