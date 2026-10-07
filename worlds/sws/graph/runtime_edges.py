"""Relation update: a runtime node's footprint relations, written into the SWS graph.

Paper §III-B, "Spatial relations": a runtime node gets the same *contains* /
*overlaps* / *adjacent* relations as the bake, from the same rule table
(:mod:`worlds.sws.graph.edge_ops`). After every insert or footprint change in
:mod:`worlds.sws.graph.runtime`, the node's stale edges are purged and its row
is scored against its own grid neighbourhood, so an upsert's cost does not
grow with the mapped area.
"""

from __future__ import annotations

import math

import numpy as np

from worlds.sws.graph.edge_ops import CODE_TO_RELATION, sparse_edges_for_rows
from worlds.sws.graph.mask_cache import MaskCache
from worlds.sws.graph.model import ObjectGraph, SpatialEdge
from worlds.sws.spatial import COMPASS_8


def emit_edges_for_rows(graph: ObjectGraph, cache: MaskCache, rows: np.ndarray) -> None:
    """Build and store the relations of the cache rows ``rows`` (a pair with
    both ends in ``rows`` is emitted once). Call after the rows' footprints are
    in the cache and, for a replace, after :func:`purge_edges`.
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
    """Append a :class:`SpatialEdge` per column row to ``graph.edges[src_fid]``
    (``src`` / ``dst`` index ``cache.fids``). Columns go to Python lists
    first: about 3x faster than per-element numpy scalars.
    """
    n = int(columns["src"].size)
    if n == 0:
        return
    fids = cache.fids
    src_idx = columns["src"].tolist()
    dst_idx = columns["dst"].tolist()
    rels = columns["relation"].tolist()
    cents = columns["cent_dir"].tolist()
    cent_dists = columns["cent_dist_m"].tolist()
    overlap_fracs = columns["overlap_frac"].tolist()

    isnan = math.isnan
    rel_lookup = CODE_TO_RELATION
    edges = graph.edges
    for i in range(n):
        src_fid = fids[src_idx[i]]
        dst_fid = fids[dst_idx[i]]
        cent_code = cents[i]
        cent_dist = cent_dists[i]
        overlap_frac = overlap_fracs[i]
        edge = SpatialEdge(
            target_id=dst_fid,
            relation=rel_lookup.get(rels[i]),
            centroid_direction=None if cent_code < 0 else COMPASS_8[cent_code],
            centroid_distance_m=None if isnan(cent_dist) else cent_dist,
            overlap_fraction=None if isnan(overlap_frac) else overlap_frac,
        )
        lst = edges.get(src_fid)
        if lst is None:
            edges[src_fid] = [edge]
        else:
            lst.append(edge)


def purge_edges(graph: ObjectGraph, fids_to_purge: list[str]) -> None:
    """Drop every edge incident to any fid in ``fids_to_purge``. Only
    materialised lists are scrubbed: a cold prior's baked list cannot hold a
    runtime node's edge, so a purge never loads every list.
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
