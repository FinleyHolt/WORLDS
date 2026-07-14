"""Per-graph rasterized-mask cache used by the unified edge builder.

``build_object_graph`` has all cell masks in hand while constructing a tile,
so the bake path can compute overlap / adjacency against the full (N, H*W)
stack in one streamed matmul. When we add a detected node at runtime, we need
the same operand — an existing-nodes mask stack plus the new node's mask —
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
from scipy.ndimage import binary_dilation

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
    """Holds rasterized cell masks for every node in an ``ObjectGraph``.

    The cache owns three aligned arrays indexed by node insertion order:

    * ``_M``   — (N, H*W) uint8 boolean masks (flattened).
    * ``_Md``  — (N, H*W) uint8 boolean 1-cell-dilated masks (flattened).
    * ``centroids`` — (N, 2) float32, row/col in grid units.
    * ``cell_counts`` — (N,) int64, size of each mask.

    Runtime upserts call :meth:`add` with one new mask per node; overlap and
    adjacency with every existing node then come from a single vectorized
    matmul against ``_M`` / ``_Md``.

    Storage uses amortised-growth capacity buffers: ``_M_buf`` is sized to
    ``_capacity`` rows, ``_n`` tracks the logical count, and the public
    ``_M`` / ``_Md`` / ``centroids`` / ``cell_counts`` properties return
    views into ``[:_n]`` so callers never see the trailing allocated rows.
    When ``_n`` hits ``_capacity``, capacity doubles in one block copy;
    amortised insert cost stays O(HW), not O(N·HW) as a per-row vstack
    would be.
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
        self._M_buf: np.ndarray = np.empty((self._capacity, self._hw), dtype=np.uint8)
        self._Md_buf: np.ndarray = np.empty((self._capacity, self._hw), dtype=np.uint8)
        self._centroids_buf: np.ndarray = np.empty(
            (self._capacity, 2), dtype=np.float32
        )
        self._cell_counts_buf: np.ndarray = np.empty((self._capacity,), dtype=np.int64)
        # Per-row tight cell-extent rectangle (rmin, cmin, rmax, cmax) for
        # the popcount kernel's cheap disjoint-pair prefilter. Strictly
        # private to MaskCache + the popcount kernel — never exposed on
        # MapObject. Empty masks store the sentinel (-1, -1, -1, -1) so
        # they always test as "disjoint" against everything.
        self._cell_extent_buf: np.ndarray = np.full(
            (self._capacity, 4), -1, dtype=np.int32
        )
        # GPU mirror — lazy. Allocated on first ``gpu_M_view`` call and kept
        # in lockstep with the host buffers via ``_sync_gpu_rows``. The
        # cumulative ingest re-issues the same N-row mask matrix to the GPU
        # every concept; pinning it on-device drops the per-concept H2D
        # transfer (~6 GB at city scale) to a per-row append.
        self._M_buf_g = None  # type: ignore[assignment]
        self._Md_buf_g = None  # type: ignore[assignment]
        # Pre-packed uint64 mirrors for the popcount intersection kernel.
        # Each row of HW bits is packed into ``n_words`` uint64s; padded so
        # ``HW_padded`` is a multiple of 64 bits. Maintained in lockstep
        # with the unpacked uint8 buffers so the >10k-pair packbits path
        # in ``edge_ops`` slices a pre-packed view instead of re-packing
        # the entire existing matrix every concept (was ~1-2 s/concept at
        # city scale).
        self._n_packed_words: int = (self._hw + 63) // 64
        self._M_buf_pk_g = None  # type: ignore[assignment]
        self._Md_buf_pk_g = None  # type: ignore[assignment]
        # GPU cell-extent mirror for the popcount kernel's disjoint-pair
        # prefilter. Populated alongside ``_M_buf_g`` in
        # ``_ensure_gpu_buffers`` and kept in sync by ``_sync_gpu_rows``.
        self._cell_extent_buf_g = None  # type: ignore[assignment]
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
        new._M_buf = self._M_buf.copy()
        new._Md_buf = self._Md_buf.copy()
        new._centroids_buf = self._centroids_buf.copy()
        new._cell_counts_buf = self._cell_counts_buf.copy()
        new._n_packed_words = self._n_packed_words
        new._cell_extent_buf = self._cell_extent_buf.copy()
        new._Md_buf_g = None  # Md is never resident; pack-on-write only.
        if self._M_buf_g is not None:
            new._M_buf_g = self._M_buf_g.copy()
            new._M_buf_pk_g = self._M_buf_pk_g.copy()  # type: ignore[union-attr]
            new._Md_buf_pk_g = self._Md_buf_pk_g.copy()  # type: ignore[union-attr]
            new._cell_extent_buf_g = self._cell_extent_buf_g.copy()  # type: ignore[union-attr]
        else:
            new._M_buf_g = None
            new._M_buf_pk_g = None
            new._Md_buf_pk_g = None
            new._cell_extent_buf_g = None
        return new

    # ---- public views (slices into the capacity buffers) ------------------

    @property
    def _M(self) -> np.ndarray:
        return self._M_buf[: self._n]

    @property
    def _Md(self) -> np.ndarray:
        return self._Md_buf[: self._n]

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
        """Double (or more) the capacity buffers to fit ``needed`` rows."""
        new_cap = self._capacity
        while new_cap < needed:
            new_cap *= 2
        M_new = np.empty((new_cap, self._hw), dtype=np.uint8)
        Md_new = np.empty((new_cap, self._hw), dtype=np.uint8)
        cent_new = np.empty((new_cap, 2), dtype=np.float32)
        cnt_new = np.empty((new_cap,), dtype=np.int64)
        bb_new = np.full((new_cap, 4), -1, dtype=np.int32)
        if self._n > 0:
            M_new[: self._n] = self._M_buf[: self._n]
            Md_new[: self._n] = self._Md_buf[: self._n]
            cent_new[: self._n] = self._centroids_buf[: self._n]
            cnt_new[: self._n] = self._cell_counts_buf[: self._n]
            bb_new[: self._n] = self._cell_extent_buf[: self._n]
        self._M_buf = M_new
        self._Md_buf = Md_new
        self._centroids_buf = cent_new
        self._cell_counts_buf = cnt_new
        self._cell_extent_buf = bb_new
        # Mirror grow on the device buffer if it exists (preserves
        # already-uploaded rows so we don't have to re-transfer them).
        if self._M_buf_g is not None:
            import cupy as cp

            M_new_g = cp.empty((new_cap, self._hw), dtype=cp.uint8)
            M_pk_new_g = cp.empty((new_cap, self._n_packed_words), dtype=cp.uint64)
            Md_pk_new_g = cp.empty((new_cap, self._n_packed_words), dtype=cp.uint64)
            bb_new_g = cp.full((new_cap, 4), -1, dtype=cp.int32)
            if self._n > 0:
                M_new_g[: self._n] = self._M_buf_g[: self._n]
                M_pk_new_g[: self._n] = self._M_buf_pk_g[: self._n]  # type: ignore[index]
                Md_pk_new_g[: self._n] = self._Md_buf_pk_g[: self._n]  # type: ignore[index]
                bb_new_g[: self._n] = self._cell_extent_buf_g[: self._n]  # type: ignore[index]
            self._M_buf_g = M_new_g
            self._M_buf_pk_g = M_pk_new_g
            self._Md_buf_pk_g = Md_pk_new_g
            self._cell_extent_buf_g = bb_new_g
        self._capacity = new_cap

    # ---- GPU mirror -------------------------------------------------------

    def _ensure_gpu_buffers(self) -> None:
        """Lazy-allocate GPU mask buffers and seed from the host buffers.

        Called the first time a consumer asks for a device view via
        :meth:`gpu_M_view`. Subsequent appends are kept in sync
        incrementally by :meth:`_sync_gpu_rows`.

        We keep the unpacked **M** mirror resident because
        ``streamed_matmul`` (prebake-overlap match) reads it directly. The
        unpacked **Md** stack is *not* persisted — only its uint64-packed
        mirror is consumed downstream (the popcount kernel reads only
        the packed views), so we pack each Md row from a temporary upload
        and discard. At city scale this saves ~6.8 GB of device memory
        on the cumulative Md buffer.
        """
        if self._M_buf_g is not None:
            return
        import cupy as cp

        self._M_buf_g = cp.empty((self._capacity, self._hw), dtype=cp.uint8)
        # ``_Md_buf_g`` intentionally stays None: only the packed mirror
        # is read after the per-row pack lands.
        self._M_buf_pk_g = cp.empty(
            (self._capacity, self._n_packed_words), dtype=cp.uint64
        )
        self._Md_buf_pk_g = cp.empty(
            (self._capacity, self._n_packed_words), dtype=cp.uint64
        )
        self._cell_extent_buf_g = cp.full((self._capacity, 4), -1, dtype=cp.int32)
        if self._n > 0:
            self._M_buf_g[: self._n] = cp.asarray(self._M_buf[: self._n])
            # Md packs straight into the packed mirror via a transient
            # unpacked upload; no persistent Md unpacked buffer.
            md_temp = cp.asarray(self._Md_buf[: self._n])
            self._pack_into_buffers(0, self._n, md_unpacked_g=md_temp)
            del md_temp
            cp.get_default_memory_pool().free_all_blocks()
            # Prebake-loaded rows arrive with sentinel host bboxes;
            # derive them from the freshly-uploaded mask buffer instead.
            self._compute_cell_extents_into_gpu(0, self._n)
            self._cell_extent_buf[: self._n] = cp.asnumpy(
                self._cell_extent_buf_g[: self._n]
            )  # type: ignore[index]

    def evict_gpu(self) -> None:
        """Drop every GPU mirror buffer and return the pool to the driver.

        The host buffers (``_M_buf`` / ``_Md_buf`` / ``_centroids_buf`` /
        ``_cell_counts_buf`` / ``_cell_extent_buf``, all valid to ``_n``)
        are the source of truth and are left untouched, so a later
        :meth:`rehydrate_gpu` — or any ``gpu_*_view`` access, which
        lazily re-seeds via :meth:`_ensure_gpu_buffers` — reconstructs a
        bit-identical device mirror. Idempotent: a no-op when nothing is
        resident.

        Dropping the device mirror lets an idle cache sit host-resident
        so its VRAM returns to the driver; the host buffers remain the
        source of truth and the mirror is rebuilt on demand.
        """
        if self._M_buf_g is None:
            return
        self._M_buf_g = None
        self._Md_buf_g = None
        self._M_buf_pk_g = None
        self._Md_buf_pk_g = None
        self._cell_extent_buf_g = None
        import cupy as cp

        cp.get_default_memory_pool().free_all_blocks()

    def rehydrate_gpu(self) -> None:
        """Re-seed the GPU mirror from the host buffers after :meth:`evict_gpu`.

        Thin wrapper over :meth:`_ensure_gpu_buffers`, which allocates
        from ``_capacity`` and deterministically re-seeds rows ``[:_n]``
        (mask upload, Md re-pack, cell-extent recompute from the
        uploaded masks). Eviction leaves the host buffers unchanged, so
        the rebuilt device buffers are bit-identical to their pre-evict
        state. Idempotent: a no-op when the mirror is already resident.
        """
        self._ensure_gpu_buffers()

    def _pack_into_buffers(self, start: int, end: int, *, md_unpacked_g=None) -> None:
        """Pack ``_M_buf_g[start:end]`` and a transient Md upload into the
        uint64-word mirrors. ``md_unpacked_g`` is the device-resident
        unpacked Md slice for the same row range; we don't keep it after
        packing so the Md-unpacked buffer does not have to stay resident.
        """
        if start >= end or self._M_buf_pk_g is None:
            return
        import cupy as cp

        from worlds.sws.graph.edge_ops import _pack_uint8_rows_to_uint64

        m_view = self._M_buf_g[start:end]  # type: ignore[index]
        self._M_buf_pk_g[start:end] = _pack_uint8_rows_to_uint64(m_view)
        if md_unpacked_g is None:
            md_unpacked_g = cp.asarray(self._Md_buf[start:end])
        self._Md_buf_pk_g[start:end] = _pack_uint8_rows_to_uint64(md_unpacked_g)

    def _compute_cell_extents_into_gpu(self, start: int, end: int) -> None:
        """Fill ``_cell_extent_buf_g[start:end]`` from ``_M_buf_g`` rows on device.

        Each row is a flat (HW,) uint8 mask. We reshape the slice to
        (rows, H, W) and reduce per-row to find the min/max nonzero row
        and column. Empty masks are tagged ``(-1, -1, -1, -1)`` so the
        prefilter rejects them outright.
        """
        if start >= end or self._cell_extent_buf_g is None:
            return
        import cupy as cp

        block = self._M_buf_g[start:end].reshape(end - start, self.H, self.W)  # type: ignore[index]
        any_in_row = block.any(axis=2)  # (rows, H) bool
        any_in_col = block.any(axis=1)  # (rows, W) bool
        H_idx = cp.arange(self.H, dtype=cp.int32)[None, :]
        W_idx = cp.arange(self.W, dtype=cp.int32)[None, :]
        SENT_HI = cp.int32(0x7FFFFFFF)
        SENT_LO = cp.int32(-1)
        rmin = cp.where(any_in_row, H_idx, SENT_HI).min(axis=1)
        rmax = cp.where(any_in_row, H_idx, SENT_LO).max(axis=1)
        cmin = cp.where(any_in_col, W_idx, SENT_HI).min(axis=1)
        cmax = cp.where(any_in_col, W_idx, SENT_LO).max(axis=1)
        empty = ~block.any(axis=(1, 2))
        rmin = cp.where(empty, cp.int32(-1), rmin).astype(cp.int32)
        rmax = cp.where(empty, cp.int32(-1), rmax).astype(cp.int32)
        cmin = cp.where(empty, cp.int32(-1), cmin).astype(cp.int32)
        cmax = cp.where(empty, cp.int32(-1), cmax).astype(cp.int32)
        self._cell_extent_buf_g[start:end, 0] = rmin
        self._cell_extent_buf_g[start:end, 1] = cmin
        self._cell_extent_buf_g[start:end, 2] = rmax
        self._cell_extent_buf_g[start:end, 3] = cmax

    def _sync_gpu_rows(self, start: int, end: int, *, md_unpacked_g=None) -> None:
        """Mirror host rows ``[start:end]`` to the device buffer if alive.

        Md is uploaded as a transient and released after packing — only
        the packed Md mirror is consumed downstream, and the unpacked Md
        stack is what would dominate the device working set at city
        scale. ``md_unpacked_g`` lets the caller supply an already-on-device
        ``(rows, H, W)`` or ``(rows, HW)`` bool/uint8 array (e.g. the
        device-resident output of :func:`dilate_masks_batch_g`); the
        sync skips the host->device round-trip in that case.
        """
        if self._M_buf_g is None or start >= end:
            return
        import cupy as cp

        self._M_buf_g[start:end] = cp.asarray(self._M_buf[start:end])
        if md_unpacked_g is None:
            md_unpacked_g = cp.asarray(self._Md_buf[start:end])
        else:
            # Caller supplied a 3D bool/uint8 device stack; flatten + cast.
            if md_unpacked_g.ndim == 3:
                md_unpacked_g = md_unpacked_g.reshape(end - start, self._hw)
            if md_unpacked_g.dtype != cp.uint8:
                md_unpacked_g = md_unpacked_g.astype(cp.uint8)
        self._pack_into_buffers(start, end, md_unpacked_g=md_unpacked_g)
        del md_unpacked_g
        self._compute_cell_extents_into_gpu(start, end)
        # Mirror the GPU bboxes back to the host buffer so host-side
        # readers of the host view (the hot path uses none, but the tests
        # touch it) see consistent values.
        self._cell_extent_buf[start:end] = cp.asnumpy(
            self._cell_extent_buf_g[start:end]
        )  # type: ignore[index]

    def gpu_M_view(self, n: int | None = None):
        """Return a device-resident ``(n, HW)`` uint8 view; lazy-init on first call."""
        self._ensure_gpu_buffers()
        if n is None:
            n = self._n
        return self._M_buf_g[:n]  # type: ignore[index]

    def gpu_Md_view(self, n: int | None = None):
        """Return a device-resident ``(n, HW)`` uint8 dilated view.

        The unpacked Md mirror is **not** kept resident at city scale to
        save ~6.8 GB of device memory. Calling this materialises it
        on demand from the host buffer; if you only need the packed
        form (the popcount intersection path) prefer
        :meth:`gpu_Md_packed_view`.
        """
        self._ensure_gpu_buffers()
        if n is None:
            n = self._n
        import cupy as cp

        return cp.asarray(self._Md_buf[:n])

    def gpu_M_packed_view(self, n: int | None = None):
        """Return a device-resident ``(n, n_words)`` uint64 packed view of
        :attr:`_M_buf_g`. The popcount intersection kernel reads from this
        directly, skipping the per-call packing of the existing-side mask
        matrix that dominated the old ingest cost at city scale.
        """
        self._ensure_gpu_buffers()
        if n is None:
            n = self._n
        return self._M_buf_pk_g[:n]  # type: ignore[index]

    def gpu_Md_packed_view(self, n: int | None = None):
        """Pre-packed dilated counterpart of :meth:`gpu_M_packed_view`."""
        self._ensure_gpu_buffers()
        if n is None:
            n = self._n
        return self._Md_buf_pk_g[:n]  # type: ignore[index]

    def gpu_cell_extent_view(self, n: int | None = None):
        """Return device-resident ``(n, 4)`` int32 bboxes for the bbox prefilter.

        Each row is ``(rmin, cmin, rmax, cmax)`` in grid-cell coordinates,
        inclusive at both ends. Empty masks store ``(-1, -1, -1, -1)`` so
        the popcount kernel's bbox-disjoint test rejects them.
        """
        self._ensure_gpu_buffers()
        if n is None:
            n = self._n
        return self._cell_extent_buf_g[:n]  # type: ignore[index]

    def add(
        self,
        fid: str,
        mask: np.ndarray,
        *,
        centroid: tuple[float, float] | None = None,
        cell_count: int | None = None,
        dilated: np.ndarray | None = None,
    ) -> None:
        """Append one node's mask to the stack. Idempotent on duplicate fid."""
        if fid in self._fid_to_idx:
            return
        self._insert_row(
            fid,
            mask,
            centroid=centroid,
            cell_count=cell_count,
            dilated=dilated,
        )

    def add_batch(
        self,
        fids: list[str],
        masks_stack: np.ndarray,
        dilated_stack: np.ndarray,
        centroids_arr: np.ndarray,
        cell_counts_arr: np.ndarray,
        *,
        dilated_stack_g=None,
    ) -> None:
        """Vectorised batch insert.

        Replaces a K-row :meth:`add` loop + ``np.vstack`` with one
        capacity grow + one block assignment. Per-row ``astype`` and
        amortised-doubling ``_grow`` calls were ~1 s of unmeasured
        overhead on the cambridge 'building' workload (3363 fresh
        nodes); this collapses both into single C-level copies.

        Inputs:
          - ``fids``: K node ids, idempotent on duplicates (skipped).
          - ``masks_stack``: (K, H, W) bool array.
          - ``dilated_stack``: (K, H, W) bool array, output of
            :func:`dilate_masks_batch_g`.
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
            masks_stack = masks_stack[keep_idx]
            dilated_stack = dilated_stack[keep_idx]
            centroids_arr = centroids_arr[keep_idx]
            cell_counts_arr = cell_counts_arr[keep_idx]
        K = len(fids)
        if K == 0:
            return
        if masks_stack.shape[1:] != (self.H, self.W):
            raise ValueError(
                f"masks_stack shape {masks_stack.shape} does not match "
                f"grid {(self.H, self.W)}"
            )
        if dilated_stack.shape != masks_stack.shape:
            raise ValueError(
                f"dilated_stack shape {dilated_stack.shape} != "
                f"masks_stack shape {masks_stack.shape}"
            )
        # Grow capacity once if needed (replaces O(log K) doublings).
        needed = self._n + K
        if needed > self._capacity:
            self._grow(needed)
        flat = masks_stack.astype(np.uint8, copy=False).reshape(K, self._hw)
        flat_d = dilated_stack.astype(np.uint8, copy=False).reshape(K, self._hw)
        sl = slice(self._n, self._n + K)
        self._M_buf[sl] = flat
        self._Md_buf[sl] = flat_d
        self._centroids_buf[sl] = centroids_arr.astype(np.float32, copy=False)
        self._cell_counts_buf[sl] = cell_counts_arr.astype(np.int64, copy=False)
        for i, fid in enumerate(fids):
            self._fid_to_idx[fid] = self._n + i
        self.fids.extend(fids)
        start = self._n
        self._n += K
        self._sync_gpu_rows(start, self._n, md_unpacked_g=dilated_stack_g)

    def replace(
        self,
        fid: str,
        mask: np.ndarray,
        *,
        centroid: tuple[float, float] | None = None,
        cell_count: int | None = None,
        dilated: np.ndarray | None = None,
    ) -> None:
        """Swap an existing node's mask row in place.

        Used by the tracked-upsert path when a detection's projected
        footprint shifts frame-to-frame. The row index stays stable so
        downstream ``_edge_columns`` src/dst arrays do not need a
        relocation pass; only the row's edges are re-emitted.
        """
        idx = self._fid_to_idx.get(fid)
        if idx is None:
            self._insert_row(
                fid,
                mask,
                centroid=centroid,
                cell_count=cell_count,
                dilated=dilated,
            )
            return
        if mask.shape != (self.H, self.W):
            raise ValueError(
                f"mask shape {mask.shape} does not match grid {(self.H, self.W)}"
            )
        bool_mask = mask.astype(bool, copy=False)
        flat = bool_mask.astype(np.uint8, copy=False).reshape(-1)
        if dilated is None:
            dilated = binary_dilation(bool_mask, structure=_DILATION_STRUCT)
        flat_d = dilated.astype(np.uint8, copy=False).reshape(-1)
        if cell_count is None:
            cell_count = int(bool_mask.sum())
        if centroid is None:
            rs, cs = np.where(bool_mask)
            if rs.size == 0:
                centroid = (0.0, 0.0)
            else:
                centroid = (float(rs.mean()), float(cs.mean()))
        self._M_buf[idx] = flat
        self._Md_buf[idx] = flat_d
        self._centroids_buf[idx, 0] = float(centroid[0])
        self._centroids_buf[idx, 1] = float(centroid[1])
        self._cell_counts_buf[idx] = np.int64(cell_count)
        self._sync_gpu_rows(idx, idx + 1)

    def _insert_row(
        self,
        fid: str,
        mask: np.ndarray,
        *,
        centroid: tuple[float, float] | None,
        cell_count: int | None,
        dilated: np.ndarray | None,
    ) -> None:
        if mask.shape != (self.H, self.W):
            raise ValueError(
                f"mask shape {mask.shape} does not match grid {(self.H, self.W)}"
            )
        bool_mask = mask.astype(bool, copy=False)
        flat = bool_mask.astype(np.uint8, copy=False).reshape(-1)
        if dilated is None:
            dilated = binary_dilation(bool_mask, structure=_DILATION_STRUCT)
        flat_d = dilated.astype(np.uint8, copy=False).reshape(-1)

        if cell_count is None:
            cell_count = int(bool_mask.sum())
        if centroid is None:
            rs, cs = np.where(bool_mask)
            if rs.size == 0:
                centroid = (0.0, 0.0)
            else:
                centroid = (float(rs.mean()), float(cs.mean()))

        if self._n >= self._capacity:
            self._grow(self._n + 1)

        idx = self._n
        self._fid_to_idx[fid] = idx
        self.fids.append(fid)
        self._M_buf[idx] = flat
        self._Md_buf[idx] = flat_d
        self._centroids_buf[idx, 0] = float(centroid[0])
        self._centroids_buf[idx, 1] = float(centroid[1])
        self._cell_counts_buf[idx] = np.int64(int(cell_count))
        self._n += 1
        self._sync_gpu_rows(idx, idx + 1)

    def overlap_with(self, flat_mask: np.ndarray) -> np.ndarray:
        """Per-existing-node count of cells in common with the given flat mask."""
        if self._n == 0:
            return np.empty((0,), dtype=np.int32)
        return self._M.astype(np.int32) @ flat_mask.astype(np.int32)

    def dilated_overlap_with(self, flat_mask: np.ndarray) -> np.ndarray:
        """Per-existing-node count of cells where the dilated existing mask meets the given mask."""
        if self._n == 0:
            return np.empty((0,), dtype=np.int32)
        return self._Md.astype(np.int32) @ flat_mask.astype(np.int32)

    # ---- public mask-geometry API (used by runtime re-ID) --

    def read_cells(self, fid: str) -> np.ndarray:
        """Return ``(N, 2) int32`` row/col cells for ``fid``.

        Reconstructed from ``_M_buf`` on demand. Raises ``KeyError`` if the
        fid is not in the cache.
        """
        idx = self._fid_to_idx.get(fid)
        if idx is None:
            raise KeyError(fid)
        flat = self._M_buf[idx]
        rows, cols = np.divmod(np.flatnonzero(flat.astype(bool)), self.W)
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
        a = self._M_buf[ia].astype(np.int32, copy=False)
        b = self._M_buf[ib].astype(np.int32, copy=False)
        inter = int(np.dot(a, b))
        if inter == 0:
            ca = int(self._cell_counts_buf[ia])
            cb = int(self._cell_counts_buf[ib])
            union = ca + cb
            return 0.0 if union <= 0 else 0.0
        ca = int(self._cell_counts_buf[ia])
        cb = int(self._cell_counts_buf[ib])
        union = ca + cb - inter
        if union <= 0:
            return 0.0
        return float(inter) / float(union)

    def iou_against_mask(self, flat_mask: np.ndarray) -> np.ndarray:
        """Per-cached-mask IoU against an arbitrary flat boolean/uint8 mask.

        Returns ``(n,) float32`` indexed by insertion order (``self.fids``).
        Empty cache returns shape ``(0,)``. The caller filters by class via
        ``self._fid_to_idx``.
        """
        if self._n == 0:
            return np.empty((0,), dtype=np.float32)
        flat = flat_mask.astype(np.int32, copy=False)
        m_int = self._M.astype(np.int32, copy=False)
        inter = m_int @ flat
        new_count = int(flat.sum())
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
        mask_a = self._M_buf[ia].reshape(self.H, self.W).astype(bool, copy=False)
        mask_b = self._M_buf[ib].reshape(self.H, self.W).astype(bool, copy=False)
        # Quick disjoint check — overlap means distance 0.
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
        mask = self._M_buf[idx].reshape(self.H, self.W).astype(bool, copy=False)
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
    cache = MaskCache(grid_shape, cell_size_m=float(graph.cell_size_m))
    for fid, node in graph.nodes.items():
        mask = mask_from_node(node, grid_shape, cells_hint=cells_by_fid.get(fid))
        cache.add(
            fid,
            mask,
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

SCHEMA_VERSION = 1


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
    np.savez_compressed(
        path,
        schema_version=np.int32(SCHEMA_VERSION),
        grid_shape=np.array([cache.grid_shape[0], cache.grid_shape[1]], dtype=np.int32),
        dilation_struct_hash=np.str_(_dilation_struct_hash()),
        graph_fid_hash=np.str_(_graph_fid_hash(cache.fids)),
        M=cache._M,
        Md=cache._Md,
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

    M = np.asarray(data["M"], dtype=np.uint8)
    Md = np.asarray(data["Md"], dtype=np.uint8)
    centroids = np.asarray(data["centroids"], dtype=np.float32)
    cell_counts = np.asarray(data["cell_counts"], dtype=np.int64)
    if not (
        M.shape[0]
        == Md.shape[0]
        == centroids.shape[0]
        == cell_counts.shape[0]
        == len(saved_fids)
    ):
        log.warning("mask cache %s row counts disagree; skipping sidecar", path)
        return None

    # Only restore rows whose fids exist in the freshly loaded graph.
    # Runtime-detected rows from a prior episode's sidecar are dropped —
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
        cache._M_buf[dst] = M[src]
        cache._Md_buf[dst] = Md[src]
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
