"""Feature graph serialization: ``{stem}_graph.npz`` holds the edges as 1-D
columns (src/dst, relation code, direction code, distance, overlap fraction,
CSR offsets); ``{stem}_nodes.json`` holds the ``MapObject`` metadata.
"""

from __future__ import annotations

import json as _json
import math
import os

import numpy as np

from worlds.sws.graph.edge_ops import CODE_TO_RELATION
from worlds.sws.graph.model import ObjectGraph, MapObject, SpatialEdge
from worlds.sws.spatial import COMPASS_8


# ---------------------------------------------------------------------------
# Relation / cardinal encoding for the binary format
# ---------------------------------------------------------------------------

# A larger row is further north; a direction is coded by its ``COMPASS_8``
# index. Any other version is refused (re-bake).
GRAPH_SCHEMA_VERSION = 4

_CODE_TO_CARDINAL: dict[int, str] = dict(enumerate(COMPASS_8))


# ---------------------------------------------------------------------------
# Node <-> dict (used by the binary format's nodes.json sidecar)
# ---------------------------------------------------------------------------


def _node_to_dict(node: MapObject) -> dict:
    """A prior node's nodes.json entry. The bake writes prior nodes only,
    and their cells live in the features.json beside it."""
    return {
        "id": node.id,
        "category": node.class_name,
        "name": node.name,
        "tags": node.tags,
        "centroid": list(node.centroid),
        "bbox": list(node.bbox),
        "cell_count": node.cell_count,
        "orientation": node.orientation,
        "orientation_confidence": node.orientation_confidence,
    }


def _dict_to_node(nd: dict) -> MapObject:
    return MapObject(
        id=nd["id"],
        class_name=nd["category"],
        name=nd["name"],
        tags=nd["tags"],
        centroid=tuple(nd["centroid"]),
        bbox=tuple(nd["bbox"]),
        cell_count=nd["cell_count"],
        orientation=nd["orientation"],
        orientation_confidence=nd["orientation_confidence"],
    )


# ---------------------------------------------------------------------------
# Binary format: npz edge columns + nodes.json
# ---------------------------------------------------------------------------


def save_graph(graph: ObjectGraph, path_stem: str) -> None:
    """Write ``build_object_graph``'s edge columns, sorted by ``src`` with
    CSR offsets (``edge_start``, ``edge_count``), and the nodes."""
    columns = graph.__dict__["_edge_columns"]
    fids = columns["fids"]
    src = columns["src"].astype(np.int32, copy=False)
    order = np.argsort(src, kind="stable")
    src = src[order]

    n_nodes = len(fids)
    edge_count = np.bincount(src, minlength=n_nodes).astype(np.int64)
    edge_start = np.zeros(n_nodes, dtype=np.int64)
    if n_nodes > 1:
        edge_start[1:] = np.cumsum(edge_count[:-1])

    np.savez(
        f"{path_stem}_graph.npz",
        fids=np.array(fids, dtype=object),
        src=src,
        dst=columns["dst"].astype(np.int32, copy=False)[order],
        relation=columns["relation"].astype(np.int8, copy=False)[order],
        cent_dir=columns["cent_dir"].astype(np.int8, copy=False)[order],
        cent_dist_m=columns["cent_dist_m"].astype(np.float32, copy=False)[order],
        overlap_frac=columns["overlap_frac"].astype(np.float32, copy=False)[order],
        edge_start=edge_start,
        edge_count=edge_count,
        cell_size_m=np.float32(float(graph.cell_size_m)),
        schema_version=np.int32(GRAPH_SCHEMA_VERSION),
    )
    nodes_doc = {fid: _node_to_dict(node) for fid, node in graph.nodes.items()}
    with open(f"{path_stem}_nodes.json", "w") as f:
        _json.dump(nodes_doc, f, separators=(",", ":"))


class LazyEdgeDict(dict):
    """Dict of ``fid -> list[SpatialEdge]`` that builds each list from the
    packed columns on first access and caches it in the underlying dict;
    a list written with ``edges[fid] = [...]`` shadows the columns.
    """

    def __init__(
        self,
        fids: list[str],
        *,
        dst: np.ndarray,
        relation: np.ndarray,
        cent_dir: np.ndarray,
        cent_dist_m: np.ndarray,
        overlap_frac: np.ndarray,
        edge_start: np.ndarray,
        edge_count: np.ndarray,
    ) -> None:
        super().__init__()
        self._fids = fids
        self._fid_to_idx = {fid: i for i, fid in enumerate(fids)}
        self._dst = dst
        self._relation = relation
        self._cent_dir = cent_dir
        self._cent_dist_m = cent_dist_m
        self._overlap_frac = overlap_frac
        self._edge_start = edge_start
        self._edge_count = edge_count

    def _materialise(self, fid: str) -> list[SpatialEdge]:
        idx = self._fid_to_idx.get(fid)
        if idx is None:
            return []
        start = int(self._edge_start[idx])
        count = int(self._edge_count[idx])
        if count == 0:
            return []
        end = start + count
        # One ``.tolist()`` per column beats per-element numpy scalars.
        fids = self._fids
        dst_list = self._dst[start:end].tolist()
        rel_list = self._relation[start:end].tolist()
        cent_dir_list = self._cent_dir[start:end].tolist()
        cent_dist_list = self._cent_dist_m[start:end].tolist()
        overlap_list = self._overlap_frac[start:end].tolist()
        relation_map = CODE_TO_RELATION
        cardinal_map = _CODE_TO_CARDINAL
        isnan = math.isnan
        return [
            SpatialEdge(
                target_id=fids[dst_list[k]],
                relation=relation_map.get(rel_list[k]),
                centroid_direction=(
                    None if cent_dir_list[k] < 0 else cardinal_map.get(cent_dir_list[k])
                ),
                centroid_distance_m=(
                    None if isnan(cent_dist_list[k]) else cent_dist_list[k]
                ),
                overlap_fraction=(None if isnan(overlap_list[k]) else overlap_list[k]),
            )
            for k in range(count)
        ]

    def __getitem__(self, fid):
        try:
            return dict.__getitem__(self, fid)
        except KeyError:
            if fid not in self._fid_to_idx:
                raise
        edges = self._materialise(fid)
        dict.__setitem__(self, fid, edges)
        return edges

    def __contains__(self, fid) -> bool:  # type: ignore[override]
        return dict.__contains__(self, fid) or fid in self._fid_to_idx

    def _all_fids(self):
        """Iterate the baked fids, then runtime-added ones."""
        seen: set[str] = set()
        for fid in self._fid_to_idx:
            seen.add(fid)
            yield fid
        for fid in dict.__iter__(self):
            if fid not in seen:
                yield fid

    def __iter__(self):
        return self._all_fids()

    def __len__(self) -> int:  # type: ignore[override]
        extras = 0
        for fid in dict.__iter__(self):
            if fid not in self._fid_to_idx:
                extras += 1
        return len(self._fid_to_idx) + extras

    def get(self, fid, default=None):  # type: ignore[override]
        try:
            return self[fid]
        except KeyError:
            return default

    def keys(self):  # type: ignore[override]
        return list(self._all_fids())

    def values(self):  # type: ignore[override]
        for fid in self._all_fids():
            yield self[fid]

    def items(self):  # type: ignore[override]
        for fid in self._all_fids():
            yield fid, self[fid]


def load_graph(path_stem: str) -> ObjectGraph:
    """Read ``{stem}_graph.npz`` + ``{stem}_nodes.json`` into an ObjectGraph
    whose edges are a :class:`LazyEdgeDict`."""
    npz_path = f"{path_stem}_graph.npz"
    nodes_path = f"{path_stem}_nodes.json"
    if not (os.path.exists(npz_path) and os.path.exists(nodes_path)):
        raise FileNotFoundError(f"No graph sidecar at {npz_path} + {nodes_path}")
    data = np.load(npz_path, allow_pickle=True)
    file_schema = int(data["schema_version"]) if "schema_version" in data.files else 0
    if file_schema != GRAPH_SCHEMA_VERSION:
        raise ValueError(
            f"{npz_path} is schema v{file_schema}, expected v{GRAPH_SCHEMA_VERSION}. "
            "Re-bake it: python -m benchmarks.citynav.bake_osm_tiles --force"
        )
    with open(nodes_path) as f:
        nodes_doc = _json.load(f)

    fids = [str(x) for x in data["fids"]]
    nodes: dict[str, MapObject] = {fid: _dict_to_node(nodes_doc[fid]) for fid in fids}
    edges = LazyEdgeDict(
        fids,
        dst=data["dst"],
        relation=data["relation"],
        cent_dir=data["cent_dir"],
        cent_dist_m=data["cent_dist_m"],
        overlap_frac=data["overlap_frac"],
        edge_start=data["edge_start"],
        edge_count=data["edge_count"],
    )
    return ObjectGraph(nodes=nodes, edges=edges, cell_size_m=float(data["cell_size_m"]))
