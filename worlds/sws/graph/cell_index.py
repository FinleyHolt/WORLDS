"""Sparse occupancy store for world-state footprints.

Object footprints are stored as sorted flat cell ids (``r * W + c``), one
array per row, with a coarse bucket index over the grid so a query
returns only the rows that can possibly touch a given footprint.

This is the representation the data already has: bakes ship cell lists
in their ``*_nodes.json`` sidecars. Storage here is O(occupied cells), which is O(area). The dense
``(N, H*W)`` uint8 form is O(area²): on the birmingham bake its 8,914
footprints occupy 286,587 cells total, 1.15 MB as int32 cell lists
against 3.92 GB dense.

Pure numpy on purpose, like every module the runtime upsert runs: the
store needs no GPU.

``DILATION_STRUCT`` is what "adjacent" means everywhere: the bake dilates
each footprint mask by it (``builder``), the runtime's cell-list walk
reproduces that dilation (:func:`dilate_cells`), and the mask-cache
sidecar's guard hashes it (``mask_cache``).
"""

from __future__ import annotations

import numpy as np

#: The one-cell, 8-connected dilation an ``adjacent`` relation is measured by.
DILATION_STRUCT = np.ones((3, 3), dtype=bool)
# Its (row, col) offsets about the centre cell.
_DILATION_OFFSETS = np.argwhere(DILATION_STRUCT) - np.array(DILATION_STRUCT.shape) // 2

# Cells per side of a bucket. 64 cells is 128 m on the 2 m CityNav grid,
# which holds ~80 objects at the measured 4,253 nodes/km². Bucket size
# trades registration cost (large footprints span more buckets) against
# candidate-set size. It does not affect output, only how many pairs the
# exact scorer has to reject.
TILE = 64


def dilate_cells(cells: np.ndarray, H: int, W: int) -> np.ndarray:
    """Flat cell ids of the dilation of ``cells`` by ``DILATION_STRUCT``.

    Matches ``binary_dilation(mask, DILATION_STRUCT)`` exactly. Clipping
    at the grid border turns an offset that leaves the grid into the one
    that stops at the border, which the full 3x3 block also holds, so the
    clip introduces no spurious cell.
    """
    if cells.size == 0:
        return cells
    r, c = np.divmod(cells, W)
    rr = np.clip(r[None, :] + _DILATION_OFFSETS[:, :1], 0, H - 1)  # (k, n)
    cc = np.clip(c[None, :] + _DILATION_OFFSETS[:, 1:], 0, W - 1)  # (k, n)
    return np.unique((rr * W + cc).ravel())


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
        # Bucket entries for the row's previous footprint stay
        # registered. A stale entry only widens a candidate set and the
        # exact scorer rejects it, so output is unaffected; the bucket
        # lists grow with repeated replaces of one row.
        self._register(idx, cells)

    def _register(self, idx: int, cells: np.ndarray) -> None:
        if cells.size == 0:
            return
        r, c = np.divmod(cells, self.W)
        bucket_ids = (r // self.tile) * self._tile_cols + (c // self.tile)
        for b in np.unique(bucket_ids):
            self._buckets.setdefault(int(b), []).append(idx)

    def candidates(self, cells: np.ndarray) -> np.ndarray:
        """Row ids that could touch the dilation of ``cells``.

        A superset: every row whose footprint touches the dilation of
        ``cells`` shares a bucket with it, so nothing adjacent is missed.
        Rows that merely share a bucket are rejected later by the exact
        cell-level scorer.
        """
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
