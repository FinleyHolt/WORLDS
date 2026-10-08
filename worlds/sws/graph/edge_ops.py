"""Edge construction: one rule table for the prior graph's build
(``builder``) and the runtime upserts (``runtime``).

:func:`sparse_edges_for_rows` scores rows against a :class:`CellIndex`;
:func:`emit_edge_columns` classifies overlap and dilation counts into
contains / overlaps / adjacent with a compass direction, as columns.
"""

from __future__ import annotations

import numpy as np

from worlds.sws.graph.cell_index import CellIndex
from worlds.sws.spatial import offset_compass_indices


# Edge-column encodings: a relation is a code (0 is never emitted); a
# direction is its index in ``spatial.COMPASS_8``, -1 for none.
RELATION_CODES: dict[str, int] = {"contains": 1, "overlaps": 2, "adjacent": 3}
CODE_TO_RELATION: dict[int, str | None] = {0: None} | {
    code: name for name, code in RELATION_CODES.items()
}


# ---------------------------------------------------------------------------
# Vectorised relation classification and columnar emission
# ---------------------------------------------------------------------------


def empty_edge_columns() -> dict:
    """The edge columns of a graph with no edges, in the emitted dtypes."""
    return {
        "src": np.empty((0,), dtype=np.int32),
        "dst": np.empty((0,), dtype=np.int32),
        "relation": np.empty((0,), dtype=np.int8),
        "cent_dir": np.empty((0,), dtype=np.int8),
        "cent_dist_m": np.empty((0,), dtype=np.float32),
        "overlap_frac": np.empty((0,), dtype=np.float32),
    }


def emit_edge_columns(
    *,
    src_idx: np.ndarray,
    dst_idx: np.ndarray,
    overlap: np.ndarray,
    dilated_hit: np.ndarray,
    ca: np.ndarray,
    cb: np.ndarray,
    dr: np.ndarray,
    dc: np.ndarray,
    cent_dist_m: np.ndarray,
) -> dict:
    """Classify each (src, dst) pair and emit edge columns, both directions.

    Inputs are (P,) arrays: ``src_idx`` / ``dst_idx`` index the caller's fid
    table; ``overlap`` and ``dilated_hit`` are cell-count intersections;
    ``ca`` / ``cb`` are the cell counts; ``dr`` / ``dc`` are target minus
    source in grid cells (a row step is a step north). Disjoint pairs are
    dropped. The reverse edge takes the opposite direction and the
    contains-asymmetric relation.
    """
    is_overlap = overlap > 0
    is_adjacent = (~is_overlap) & (dilated_hit > 0)
    keep = is_overlap | is_adjacent

    if not np.any(keep):
        return empty_edge_columns()

    src_idx = src_idx[keep]
    dst_idx = dst_idx[keep]
    overlap = overlap[keep]
    cent_dist_m = cent_dist_m[keep]
    dr = dr[keep]
    dc = dc[keep]
    ca = ca[keep]
    cb = cb[keep]
    is_overlap = is_overlap[keep]
    is_adjacent = is_adjacent[keep]
    n_kept = int(src_idx.shape[0])

    bucket_fwd = offset_compass_indices(dr, dc)
    bucket_rev = (bucket_fwd + 4) % 8

    mutual = is_overlap & (overlap == ca) & (overlap == cb)
    a_contains_b = is_overlap & (~mutual) & (overlap == cb)  # source contains target
    b_contains_a = is_overlap & (~mutual) & (overlap == ca)  # target contains source
    partial = is_overlap & (~mutual) & (~a_contains_b) & (~b_contains_a)

    # The contained-in half of an asymmetric contains pair has no relation
    # name (rel=0) and is dropped; the other half records ``contains``.
    contains = RELATION_CODES["contains"]
    rel_ij = np.zeros(n_kept, dtype=np.int8)
    rel_ij[a_contains_b] = contains
    rel_ij[mutual] = contains
    rel_ij[partial] = RELATION_CODES["overlaps"]
    rel_ij[is_adjacent] = RELATION_CODES["adjacent"]

    rel_ji = np.zeros(n_kept, dtype=np.int8)
    rel_ji[b_contains_a] = contains
    rel_ji[mutual] = contains
    rel_ji[partial] = RELATION_CODES["overlaps"]
    rel_ji[is_adjacent] = RELATION_CODES["adjacent"]

    keep_ij = rel_ij != 0
    keep_ji = rel_ji != 0

    cent_dir_ij = np.where(
        a_contains_b | mutual, np.int8(-1), bucket_fwd.astype(np.int8)
    )
    cent_dir_ji = np.where(
        b_contains_a | mutual, np.int8(-1), bucket_rev.astype(np.int8)
    )

    cent_dist_arr = np.round(cent_dist_m.astype(np.float32), 1)
    overlap_smaller = np.minimum(ca, cb).astype(np.float32)
    overlap_frac = np.where(
        partial & (overlap_smaller > 0),
        np.round(overlap.astype(np.float32) / np.maximum(overlap_smaller, 1e-9), 3),
        np.float32(np.nan),
    )

    fwd_src = src_idx.astype(np.int32)
    fwd_dst = dst_idx.astype(np.int32)
    return {
        "src": np.concatenate([fwd_src[keep_ij], fwd_dst[keep_ji]]),
        "dst": np.concatenate([fwd_dst[keep_ij], fwd_src[keep_ji]]),
        "relation": np.concatenate([rel_ij[keep_ij], rel_ji[keep_ji]]),
        "cent_dir": np.concatenate([cent_dir_ij[keep_ij], cent_dir_ji[keep_ji]]),
        "cent_dist_m": np.concatenate(
            [cent_dist_arr[keep_ij], cent_dist_arr[keep_ji]]
        ),
        "overlap_frac": np.concatenate(
            [overlap_frac[keep_ij], overlap_frac[keep_ji]]
        ),
    }


# ---------------------------------------------------------------------------
# Sparse cell-list edge construction
# ---------------------------------------------------------------------------


def sparse_edges_for_rows(
    *,
    index: CellIndex,
    rows: np.ndarray,
    centroids: np.ndarray,
    cell_counts: np.ndarray,
    cell_size_m: float,
) -> dict:
    """Build edges for ``rows`` against the whole index, in row-id space.

    Every unordered pair touching ``rows`` is emitted once, with its reverse,
    grouped by the ``rows`` member that emitted it. ``centroids`` and
    ``cell_counts`` are full index-space arrays.
    """
    rows = np.asarray(rows, dtype=np.int64).reshape(-1)
    if rows.size == 0:
        return empty_edge_columns()

    src_all: list[np.ndarray] = []
    dst_all: list[np.ndarray] = []
    ov_all: list[np.ndarray] = []
    adj_all: list[np.ndarray] = []

    for pos in range(rows.size):
        a = int(rows[pos])
        cand, overlap, adjacency = index.score(index.cells(a))
        if cand.size == 0:
            continue
        # Drop self and the members of ``rows`` not yet processed: they emit
        # the pair on their own turn.
        keep = (adjacency > 0) & ~np.isin(cand, rows[pos:])
        if not np.any(keep):
            continue
        cand = cand[keep]
        src_all.append(np.full(cand.size, a, dtype=np.int32))
        dst_all.append(cand.astype(np.int32))
        ov_all.append(overlap[keep])
        adj_all.append(adjacency[keep])

    if not src_all:
        return empty_edge_columns()

    src = np.concatenate(src_all)
    dst = np.concatenate(dst_all)
    dr = (centroids[dst, 0] - centroids[src, 0]).astype(np.float32)
    dc = (centroids[dst, 1] - centroids[src, 1]).astype(np.float32)
    return emit_edge_columns(
        src_idx=src,
        dst_idx=dst,
        overlap=np.concatenate(ov_all),
        dilated_hit=np.concatenate(adj_all),
        ca=cell_counts[src].astype(np.int64),
        cb=cell_counts[dst].astype(np.int64),
        dr=dr,
        dc=dc,
        cent_dist_m=(np.sqrt(dr * dr + dc * dc) * np.float32(cell_size_m)).astype(
            np.float32
        ),
    )
