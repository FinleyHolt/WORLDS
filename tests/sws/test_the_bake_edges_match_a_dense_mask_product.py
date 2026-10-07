"""The bake's edge columns are the dense mask product's, byte for byte.

``build_object_graph`` emits its edges through the runtime's sparse cell
walk. The oracle here scores every pair (i < j) of three real CityNav blocks
from full ``(N, H*W)`` mask stacks and their one-cell dilations, and emits
them through the same rule table: all six columns must match in dtype,
order and bytes.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from scipy.ndimage import binary_dilation

from benchmarks.citynav.paths import REPO_ROOT
from worlds.sws.graph import build_object_graph
from worlds.sws.graph.cell_index import DILATION_STRUCT
from worlds.sws.graph.edge_ops import emit_edge_columns
from worlds.sws.graph.mask_cache import _cells_from_features
from worlds.sws.osm_prior import split_by_category

TILES = REPO_ROOT / "tiles" / "citynav_2m_osmv3"
COLUMNS = ("src", "dst", "relation", "cent_dir", "cent_dist_m", "overlap_frac")


def _dense_columns(graph, features, H, W, cell_size_m):
    fids = list(graph.nodes)
    n = len(fids)
    by_fid = _cells_from_features(features)
    M = np.zeros((n, H, W), dtype=np.int64)
    for i, fid in enumerate(fids):
        cells = np.asarray(by_fid[fid])
        ok = (cells[:, 0] >= 0) & (cells[:, 0] < H) & (cells[:, 1] >= 0) & (cells[:, 1] < W)
        M[i, cells[ok, 0], cells[ok, 1]] = 1
    Md = np.stack([binary_dilation(m, structure=DILATION_STRUCT) for m in M]).astype(np.int64)
    M, Md = M.reshape(n, -1), Md.reshape(n, -1)
    overlap, dilated = M @ M.T, Md @ M.T
    iu, ju = np.triu_indices(n, k=1)
    keep = dilated[iu, ju] > 0
    iu, ju = iu[keep], ju[keep]
    cent = np.asarray([graph.nodes[f].centroid for f in fids], dtype=np.float32)
    counts = np.asarray([graph.nodes[f].cell_count for f in fids], dtype=np.int64)
    dr, dc = cent[ju, 0] - cent[iu, 0], cent[ju, 1] - cent[iu, 1]
    return emit_edge_columns(
        src_idx=iu,
        dst_idx=ju,
        overlap=overlap[iu, ju].astype(np.int32),
        dilated_hit=dilated[iu, ju].astype(np.int32),
        ca=counts[iu],
        cb=counts[ju],
        dr=dr,
        dc=dc,
        cent_dist_m=np.sqrt(dr * dr + dc * dc) * np.float32(cell_size_m),
    )


@pytest.mark.parametrize("block", ["birmingham_block_13", "birmingham_block_11", "cambridge_block_33"])
def test_the_bake_edges_match_a_dense_mask_product(block):
    meta = json.loads((TILES / f"{block}_meta.json").read_text())
    H, W = (int(v) for v in meta["grid_shape"])
    cell = float(meta["cell_size_m"])
    features = split_by_category(json.loads((TILES / f"{block}_features.json").read_text())["prior"])
    graph = build_object_graph(features, cell_size_m=cell, grid_shape=(H, W))
    got = graph.__dict__["_edge_columns"]
    want = _dense_columns(graph, features, H, W, cell)
    assert got["fids"] == list(graph.nodes)
    assert want["src"].size > 0
    for k in COLUMNS:
        assert got[k].dtype == want[k].dtype, k
        assert got[k].tobytes() == want[k].tobytes(), k
