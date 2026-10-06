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

Edges land in ``graph.edges``, the dict-of-lists every consumer iterates (a
``LazyEdgeDict`` materialises a prior node's list on demand, before a runtime
edge is appended to it).
"""

from __future__ import annotations

import math

import numpy as np

from worlds.sws.graph.edge_ops import CODE_TO_RELATION, sparse_edges_for_rows
from worlds.sws.graph.mask_cache import MaskCache
from worlds.sws.graph.model import ObjectGraph, SpatialEdge
from worlds.sws.spatial import COMPASS_8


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


def purge_edges(graph: ObjectGraph, fids_to_purge: list[str]) -> None:
    """Drop every edge incident to any fid in ``fids_to_purge``.

    Run before a replaced row's edges are re-emitted. Only the lists
    already materialised are scrubbed: a runtime node's edges are always
    in a materialised list (:func:`apply_edge_columns` reads a prior's list
    before appending to it), and a cold prior's baked list holds none, so
    a purge never forces every list into memory.
    """
    fid_set = set(fids_to_purge)
    if not fid_set:
        return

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
