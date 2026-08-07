"""The sparse edge path must emit the same edges as the dense one.

``sparse_edges_for_rows`` replaces the dense ``(N, H*W)`` mask matmul in
``edges_for_new_rows`` with a bucketed cell-list intersection. Storage
drops from O(area squared) to O(occupied cells) and per-insert cost stops
growing with the size of the mapped area, but the emitted edge set has to
be unchanged: same relations, same cardinals, same overlap fractions.

The cell-index checks below run anywhere. The dense comparison needs
CuPy, which ``edge_ops`` requires for its GPU kernels, so it skips on a
CPU-only host.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.ndimage import binary_dilation

from worlds.sws.graph.cell_index import CellIndex, dilate_cells
from worlds.sws.graph.mask_cache import (
    _DILATION_STRUCT,
    cells_for_node,
    mask_from_node,
)
from worlds.sws.graph.model import MapObject

try:
    import cupy  # noqa: F401

    HAVE_CUPY = True
except Exception:  # noqa: BLE001 (GPU optional)
    HAVE_CUPY = False

needs_gpu = pytest.mark.skipif(HAVE_CUPY is False, reason="edge_ops requires CuPy")


def _random_blobs(rng, n, H, W, hi=8):
    cells = []
    for _ in range(n):
        r0 = int(rng.integers(0, H - hi))
        c0 = int(rng.integers(0, W - hi))
        h = int(rng.integers(1, hi))
        w = int(rng.integers(1, hi))
        rr, cc = np.meshgrid(
            np.arange(r0, r0 + h), np.arange(c0, c0 + w), indexing="ij"
        )
        cells.append(np.unique((rr * W + cc).ravel()).astype(np.int32))
    return cells


def _dense(cells, H, W):
    M = np.zeros((len(cells), H * W), dtype=np.int64)
    for i, c in enumerate(cells):
        M[i, c] = 1
    return M


def _index_of(cells, H, W):
    index = CellIndex((H, W))
    for c in cells:
        index.add(c)
    return index


def test_dilate_cells_matches_binary_dilation():
    """The cell-list dilation is the structuring element, border included."""
    rng = np.random.default_rng(7)
    H, W = 17, 23
    mask = rng.random((H, W)) < 0.15
    mask[0, :] |= rng.random(W) < 0.4  # force border cells
    mask[:, -1] |= rng.random(H) < 0.4

    flat = np.flatnonzero(mask.reshape(-1)).astype(np.int32)
    want = np.flatnonzero(
        binary_dilation(mask, structure=_DILATION_STRUCT).reshape(-1)
    ).astype(np.int32)
    np.testing.assert_array_equal(dilate_cells(flat, H, W), want)


def test_score_matches_dense_intersection():
    """Bucketing must not lose a neighbour the dense product would find."""
    rng = np.random.default_rng(11)
    H, W = 96, 96  # wider than one 64-cell bucket in both axes
    cells = _random_blobs(rng, 150, H, W)
    index = _index_of(cells, H, W)
    M = _dense(cells, H, W)

    for probe in range(0, 150, 7):
        dil = np.zeros(H * W, dtype=np.int64)
        dil[dilate_cells(cells[probe], H, W)] = 1
        want_ov = M @ M[probe]
        want_adj = M @ dil

        rows, overlap, adjacency = index.score(cells[probe])
        got_ov = np.zeros(150, dtype=np.int64)
        got_adj = np.zeros(150, dtype=np.int64)
        got_ov[rows] = overlap
        got_adj[rows] = adjacency

        np.testing.assert_array_equal(got_ov, want_ov)
        np.testing.assert_array_equal(got_adj > 0, want_adj > 0)


def test_iou_pairs_matches_dense_iou():
    rng = np.random.default_rng(5)
    H, W = 96, 96
    cells = _random_blobs(rng, 120, H, W)
    index = _index_of(cells, H, W)
    counts = np.array([c.size for c in cells], dtype=np.int64)
    M = _dense(cells, H, W)

    rows = rng.permutation(120)[:40].astype(np.int64)  # scrambled, as classes arrive
    threshold = 0.25

    inter = M[rows] @ M[rows].T
    union = counts[rows][:, None] + counts[rows][None, :] - inter
    iou = inter.astype(np.float32) / np.maximum(union, 1).astype(np.float32)
    iu, ju = np.triu_indices(rows.size, k=1)
    high = iou[iu, ju] > np.float32(threshold)
    want = sorted(zip(iu[high].tolist(), ju[high].tolist()))

    pi, pj, pv = index.iou_pairs(rows, counts, threshold=threshold)
    assert sorted(zip(pi.tolist(), pj.tolist())) == want
    assert np.all(pi < pj)
    np.testing.assert_array_equal(pv, iou[pi, pj])


def _canon(d: dict) -> list[tuple]:
    """Every emitted column, sorted, with NaN made comparable."""

    def clean(x):
        v = float(x)
        return "nan" if math.isnan(v) else round(v, 6)

    return sorted(
        (
            int(s),
            int(t),
            int(rel),
            int(cd),
            int(ad),
            clean(ac),
            clean(dist),
            clean(of),
            clean(avd),
        )
        for s, t, rel, cd, ad, ac, dist, of, avd in zip(
            d["src"],
            d["dst"],
            d["relation"],
            d["cent_dir"],
            d["avs_dir"],
            d["avs_conf"],
            d["cent_dist_m"],
            d["overlap_frac"],
            d["avs_dist_m"],
        )
    )


@needs_gpu
def test_sparse_matches_dense_edge_columns():
    """Dense and sparse agree on all nine emitted columns.

    The dense oracle walks the tile in batches, the way the runtime
    upsert drives it, so each unordered pair is scored once. The sparse
    side takes a single whole-tile call. Agreement therefore covers both
    the kernel and the pair-visiting rule.
    """
    from worlds.sws.graph.edge_ops import (
        concat_edge_columns,
        edges_for_new_rows,
        sparse_edges_for_rows,
    )

    rng = np.random.default_rng(3)
    H, W = 96, 96
    n, batch = 200, 64
    cells = _random_blobs(rng, n, H, W, hi=6)
    centroids = np.asarray(
        [
            (float(np.divmod(c, W)[0].mean()), float(np.divmod(c, W)[1].mean()))
            for c in cells
        ],
        dtype=np.float32,
    )
    counts = np.asarray([c.size for c in cells], dtype=np.int64)

    M = np.zeros((n, H * W), dtype=np.uint8)
    Md = np.zeros_like(M)
    for i, c in enumerate(cells):
        M[i, c] = 1
        Md[i, dilate_cells(c, H, W)] = 1

    chunks = []
    for start in range(0, n, batch):
        end = min(start + batch, n)
        chunks.append(
            edges_for_new_rows(
                existing_M=M[:start],
                existing_Md=Md[:start],
                existing_centroids=centroids[:start],
                existing_cell_counts=counts[:start],
                new_M=M[start:end],
                new_Md=Md[start:end],
                new_centroids=centroids[start:end],
                new_cell_counts=counts[start:end],
                base_idx=start,
                cell_size_m=2.0,
            )
        )
    dense = concat_edge_columns(chunks)

    sparse = sparse_edges_for_rows(
        index=_index_of(cells, H, W),
        rows=np.arange(n),
        centroids=centroids,
        cell_counts=counts,
        cell_size_m=2.0,
    )

    assert dense["src"].size > 0
    assert _canon(dense) == _canon(sparse)


# ---------------------------------------------------------------------
# cells_for_node must be interchangeable with rasterise-then-scan.
#
# The cache stores cells, so the bake and the runtime upsert hand it
# cells directly rather than a full-grid mask for it to scan back. That
# is what keeps a cumulative ingest linear in mapped area, and it is
# safe only if the two agree exactly.


def _map_object(**kw) -> MapObject:
    base = dict(
        id="n",
        class_name="buildings",
        name=None,
        tags={},
        centroid=(0, 0),
        bbox=(0, 0, 0, 0),
        cell_count=0,
        orientation=None,
        orientation_confidence=0.0,
    )
    base.update(kw)
    return MapObject(**base)


def _assert_cells_agree(node, grid, cells_hint=None):
    want = np.flatnonzero(
        mask_from_node(node, grid, cells_hint=cells_hint).reshape(-1)
    ).astype(np.int32)
    got = cells_for_node(node, grid, cells_hint=cells_hint)
    np.testing.assert_array_equal(got, want)
    return got


def test_cells_for_node_matches_rasterised_mask():
    rng = np.random.default_rng(17)
    grid = (40, 37)
    for _ in range(200):
        n_cells = int(rng.integers(0, 30))
        raw = rng.integers(-3, 43, size=(n_cells, 2)).tolist()  # some out of grid
        bbox = (
            int(rng.integers(-5, 40)),
            int(rng.integers(-5, 40)),
            int(rng.integers(-5, 45)),
            int(rng.integers(-5, 45)),
        )
        node = _map_object(bbox=bbox)
        _assert_cells_agree(node, grid, cells_hint=raw or None)
        node.cells = np.asarray(raw, dtype=np.int64).reshape(-1, 2) if raw else None
        _assert_cells_agree(node, grid)


def test_cells_for_node_deduplicates_and_clips():
    grid = (8, 8)
    node = _map_object(bbox=(0, 0, 7, 7))
    hint = [[1, 1], [1, 1], [-1, 3], [3, 99], [2, 2], [7, 7], [8, 0]]
    got = _assert_cells_agree(node, grid, cells_hint=hint)
    assert got.tolist() == [1 * 8 + 1, 2 * 8 + 2, 7 * 8 + 7]


def test_cells_for_node_falls_back_to_a_clipped_bbox():
    grid = (6, 6)
    assert _assert_cells_agree(_map_object(bbox=(-4, -4, 99, 1)), grid).size == 6 * 2
    assert _assert_cells_agree(_map_object(bbox=(5, 5, 1, 1)), grid).size == 0
    assert (
        _assert_cells_agree(_map_object(bbox=(1, 1, 2, 2)), grid, cells_hint=[]).size
        == 4
    )
