"""Relation update: a runtime node's footprint relations, written into the SWS graph.

Paper §III-B, "Spatial relations": the graph precomputes three footprint
relations, *contains*, *overlaps* and *adjacent*, and answers metric and
directional queries by centroid distance and compass bearing. A node that
perception adds at runtime gets the same relations from the same rule table
the bake runs (:mod:`worlds.sws.graph.edge_ops`), so Find and Inspect read a
runtime node's relations exactly as they read a prior node's. This is the
step of every upsert in :mod:`worlds.sws.graph.runtime` that follows a
node's insert or a change of its footprint: its stale edges are purged and
its row is scored against its own grid neighbourhood
(:func:`~worlds.sws.graph.edge_ops.sparse_edges_for_rows`), so the cost of
an upsert does not grow with the mapped area.

Edges land in two stores: ``graph.edges``, the dict-of-lists every consumer
iterates (a ``LazyEdgeDict`` materialises a prior node's list on demand),
and the packed ``graph._edge_columns`` that ``save_graph`` persists.
"""

from __future__ import annotations

import math

import numpy as np

from worlds.sws.graph.edge_ops import CODE_TO_RELATION, concat_edge_columns, sparse_edges_for_rows
from worlds.sws.graph.mask_cache import MaskCache, get_mask_cache
from worlds.sws.graph.model import ObjectGraph, SpatialEdge
from worlds.sws.spatial import COMPASS_8

#: The packed edge columns, in the order ``_edge_columns`` stores them.
EDGE_COLUMN_KEYS = (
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


def emit_edges_for_rows(graph: ObjectGraph, cache: MaskCache, rows: np.ndarray) -> None:
    """Build and store the relations of the cache rows ``rows``.

    Each row is scored against its grid neighbourhood, and a pair whose two
    ends are both in ``rows`` is emitted once, so a batch of inserted or
    replaced rows needs no exclusion set. Called after the rows' footprints
    are in the cache: a fresh insert, or a replace after
    :func:`purge_edges` dropped the row's old edges.
    """
    columns = sparse_edges_for_rows(
        index=cache._cell_index,
        rows=rows,
        centroids=cache.centroids,
        cell_counts=cache.cell_counts,
        cell_size_m=float(graph.cell_size_m),
    )
    apply_edge_columns(graph, cache, columns)
    append_edge_columns(graph, columns)


def apply_edge_columns(graph: ObjectGraph, cache: MaskCache, columns: dict) -> None:
    """Materialise packed column rows into the dict-of-lists edge store.

    The column ``src`` / ``dst`` indices point into ``cache.fids``. For
    each emitted row we rebuild a :class:`SpatialEdge` and append it to
    ``graph.edges[src_fid]``.

    Hot path at K=5000+ ingest: convert numpy columns to Python lists
    once so the per-row inner loop reads native ints/floats (~3x
    faster than per-iter ``int(col[i])`` numpy-scalar coercion).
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
    rel_lookup = CODE_TO_RELATION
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
            centroid_direction=None if cent_code < 0 else COMPASS_8[cent_code],
            avs_direction=None if avs_code < 0 else COMPASS_8[avs_code],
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


def append_edge_columns(graph: ObjectGraph, new_columns: dict) -> None:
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
    merged = concat_edge_columns([{k: existing[k] for k in EDGE_COLUMN_KEYS}, new_columns])
    for k, v in merged.items():
        existing[k] = v


def purge_edges(graph: ObjectGraph, cache: MaskCache, fids_to_purge: list[str]) -> None:
    """Drop every edge incident to any fid in ``fids_to_purge``.

    Run before a replaced row's edges are re-emitted. The columnar store
    is filtered first, by one ``np.isin`` keep mask (it is the source of
    truth for ``save_graph`` and for ``LazyEdgeDict``'s materialisation;
    ``cache.replace`` keeps the row index, so the mask stays valid). The
    dict-of-lists side then scrubs only the lists already materialised: a
    cold fid rebuilds from the filtered columns on its next read, so a
    purge never forces every list into memory.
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
                for key in EDGE_COLUMN_KEYS:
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
