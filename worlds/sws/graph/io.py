"""Feature graph serialization.

Two on-disk formats are supported:

1. ``{stem}_graph.npz`` + ``{stem}_nodes.json`` (preferred; binary edges).
   Edges are stored as a handful of 1-D numpy columns (src/dst indices,
   relation code, direction codes, distances, overlap fraction). A
   per-node JSON carries the ``MapObject`` metadata. Writes are ~100x
   faster than JSON and files are 10–30x smaller for dense mosaics.

2. ``{stem}_graph.json`` (legacy; nested dicts). Still loaded for
   back-compat with existing baked per-block tiles.

Both formats deserialize into the same ``ObjectGraph`` shape the
resolver queries, so downstream tool calls see byte-identical results.
"""

from __future__ import annotations

import json as _json
import math
import os

import numpy as np

from worlds.sws.graph.model import ObjectGraph, MapObject, SpatialEdge


# ---------------------------------------------------------------------------
# Relation / cardinal encoding for the binary format
# ---------------------------------------------------------------------------

# Bumped from 1 to 2 when Phase 2 of the parse-first tool-surface fix
# stopped emitting ``relation=null`` proximity edges. Tiles baked under
# version 1 still contained those edges; on load we filter them out and
# log a re-bake warning so we never let legacy proximity edges leak into
# ``graph.edges`` (the resolver's tool surface is bounded against the
# Phase 2 model and assumes proximity flows through ObjectGraph.proximity).
GRAPH_SCHEMA_VERSION = 2

_RELATION_TO_CODE: dict[str | None, int] = {
    None: 0,
    "contains": 1,
    "overlaps": 2,
    "adjacent": 3,
}
_CODE_TO_RELATION: dict[int, str | None] = {v: k for k, v in _RELATION_TO_CODE.items()}

_CARDINAL_ORDER: tuple[str, ...] = (
    "east",
    "northeast",
    "north",
    "northwest",
    "west",
    "southwest",
    "south",
    "southeast",
)
_CARDINAL_TO_CODE: dict[str, int] = {name: i for i, name in enumerate(_CARDINAL_ORDER)}
_CODE_TO_CARDINAL: dict[int, str] = {i: name for i, name in enumerate(_CARDINAL_ORDER)}


def _cardinal_code(name: str | None) -> int:
    """Encode an 8-cardinal string to int8; -1 means unset."""
    if name is None:
        return -1
    return _CARDINAL_TO_CODE.get(name, -1)


def _cardinal_name(code: int) -> str | None:
    if code < 0:
        return None
    return _CODE_TO_CARDINAL.get(int(code))


# ---------------------------------------------------------------------------
# Node <-> dict (shared by JSON + binary formats)
# ---------------------------------------------------------------------------


def _node_to_dict(node: MapObject) -> dict:
    nd: dict = {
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
    if node.geo is not None:
        nd["geo"] = list(node.geo)
    if node.boundary is not None:
        nd["boundary"] = node.boundary
    if node.provenance != "prebaked":
        nd["provenance"] = node.provenance
    if node.first_seen_t is not None:
        nd["first_seen_t"] = node.first_seen_t
    if node.last_seen_t is not None:
        nd["last_seen_t"] = node.last_seen_t
    if node.observation_count:
        nd["observation_count"] = node.observation_count
    if node.confidence != 1.0:
        nd["confidence"] = node.confidence
    if node.is_target_confidence != 0.0:
        nd["is_target_confidence"] = node.is_target_confidence
    if node.embedding is not None:
        nd["embedding"] = list(node.embedding)
    if node.evidence_refs:
        nd["evidence_refs"] = list(node.evidence_refs)
    if node.descriptions:
        nd["descriptions"] = list(node.descriptions)
    if node.semantic_attributes:
        nd["semantic_attributes"] = {
            k: dict(v) for k, v in node.semantic_attributes.items()
        }
    if node.track_id is not None:
        nd["track_id"] = node.track_id
    if node.mask_belief is not None:
        voxels, values = node.mask_belief
        nd["mask_belief_voxels"] = [list(v) for v in voxels]
        nd["mask_belief_values"] = [float(v) for v in values]
    if node.voxel_z_range is not None:
        nd["voxel_z_range"] = [
            float(node.voxel_z_range[0]),
            float(node.voxel_z_range[1]),
        ]
    if node.cells is not None:
        nd["cells"] = [[int(r), int(c)] for r, c in node.cells]
    return nd


def _dict_to_node(nd: dict) -> MapObject:
    geo_raw = nd.get("geo")
    embedding_raw = nd.get("embedding")
    return MapObject(
        id=nd["id"],
        class_name=nd["category"],
        name=nd["name"],
        tags=nd["tags"],
        centroid=tuple(nd["centroid"]),
        bbox=tuple(nd.get("bbox", [0, 0, 0, 0])),
        cell_count=nd["cell_count"],
        orientation=nd.get("orientation"),
        orientation_confidence=nd.get("orientation_confidence", 0.0),
        geo=tuple(geo_raw) if geo_raw else None,
        boundary=nd.get("boundary"),
        provenance=nd.get("provenance", "prebaked"),
        first_seen_t=nd.get("first_seen_t"),
        last_seen_t=nd.get("last_seen_t"),
        observation_count=nd.get("observation_count", 0),
        confidence=nd.get("confidence", 1.0),
        is_target_confidence=nd.get("is_target_confidence", 0.0),
        embedding=list(embedding_raw) if embedding_raw else None,
        evidence_refs=list(nd.get("evidence_refs", [])),
        descriptions=list(nd.get("descriptions", [])),
        semantic_attributes={
            k: {str(val): int(cnt) for val, cnt in counts.items()}
            for k, counts in nd.get("semantic_attributes", {}).items()
        },
        track_id=nd.get("track_id"),
        mask_belief=(
            (
                [list(v) for v in nd["mask_belief_voxels"]],
                [float(v) for v in nd["mask_belief_values"]],
            )
            if "mask_belief_voxels" in nd and "mask_belief_values" in nd
            else None
        ),
        voxel_z_range=(
            (float(nd["voxel_z_range"][0]), float(nd["voxel_z_range"][1]))
            if "voxel_z_range" in nd
            else None
        ),
        cells=(
            np.asarray(nd["cells"], dtype=np.int32).reshape(-1, 2)
            if "cells" in nd
            else None
        ),
    )


# ---------------------------------------------------------------------------
# Legacy JSON serialization (kept for tiles baked before the binary format)
# ---------------------------------------------------------------------------


def serialize_graph(graph: ObjectGraph) -> dict:
    """Serialize an ``ObjectGraph`` to a JSON-compatible dict (legacy)."""
    nodes = {fid: _node_to_dict(node) for fid, node in graph.nodes.items()}
    edges = {}
    for fid, edge_list in graph.edges.items():
        out_list = []
        for e in edge_list:
            edge_dict: dict = {"target_id": e.target_id, "relation": e.relation}
            if e.centroid_direction is not None:
                edge_dict["centroid_direction"] = e.centroid_direction
            if e.avs_direction is not None:
                edge_dict["avs_direction"] = e.avs_direction
            if e.avs_confidence is not None:
                edge_dict["avs_confidence"] = e.avs_confidence
            if e.centroid_distance_m is not None:
                edge_dict["centroid_distance_m"] = e.centroid_distance_m
            if e.overlap_fraction is not None:
                edge_dict["overlap_fraction"] = e.overlap_fraction
            if e.avs_distance_m is not None:
                edge_dict["avs_distance_m"] = e.avs_distance_m
            out_list.append(edge_dict)
        edges[fid] = out_list
    out: dict = {
        "nodes": nodes,
        "edges": edges,
        "cell_size_m": float(graph.cell_size_m),
    }
    if graph.step_index:
        out["step_index"] = graph.step_index
    if graph.tau is not None:
        out["tau"] = graph.tau
    return out


def deserialize_graph(data: dict) -> ObjectGraph:
    """Deserialize a JSON-parsed graph dict (legacy)."""
    nodes = {fid: _dict_to_node(nd) for fid, nd in data["nodes"].items()}
    edges = {}
    for fid, edge_list in data["edges"].items():
        edges[fid] = [
            SpatialEdge(
                target_id=e["target_id"],
                relation=e.get("relation"),
                # Older tiles stored "direction" / "confidence" instead of
                # the split centroid_ / avs_ fields.
                centroid_direction=e.get("centroid_direction") or e.get("direction"),
                avs_direction=e.get("avs_direction") or e.get("direction"),
                avs_confidence=e.get("avs_confidence", e.get("confidence")),
                overlap_fraction=e.get("overlap_fraction"),
                centroid_distance_m=e.get("centroid_distance_m"),
                avs_distance_m=e.get("avs_distance_m"),
            )
            for e in edge_list
        ]
    if "cell_size_m" not in data:
        raise ValueError(
            "Legacy graph JSON has no cell_size_m. Re-bake the tile via "
            "scripts/rebake_citynav_local.sh."
        )
    graph = ObjectGraph(
        nodes=nodes, edges=edges, cell_size_m=float(data["cell_size_m"])
    )
    graph.step_index = int(data.get("step_index", 0))
    graph.tau = data.get("tau")
    # Rebuild per-class view.
    for fid, node in nodes.items():
        graph.objects_by_class.setdefault(node.class_name, {})[fid] = node
    return graph


# ---------------------------------------------------------------------------
# Binary format: npz edge columns + nodes.json
# ---------------------------------------------------------------------------


def save_graph_binary(graph: ObjectGraph, path_stem: str) -> None:
    """Write ``{stem}_graph.npz`` + ``{stem}_nodes.json``.

    Edge arrays are packed as 1-D numpy columns keyed by ``src`` index.
    The loader walks the ``src`` column once to split edges back into
    per-node lists — O(E) with no Python allocations during the write.
    """
    fids = list(graph.nodes.keys())
    fid_to_idx = {fid: i for i, fid in enumerate(fids)}

    total_edges = sum(len(v) for v in graph.edges.values())
    src = np.empty(total_edges, dtype=np.int32)
    dst = np.empty(total_edges, dtype=np.int32)
    relation = np.empty(total_edges, dtype=np.int8)
    cent_dir = np.empty(total_edges, dtype=np.int8)
    avs_dir = np.empty(total_edges, dtype=np.int8)
    avs_conf = np.full(total_edges, np.nan, dtype=np.float32)
    cent_dist_m = np.full(total_edges, np.nan, dtype=np.float32)
    overlap_frac = np.full(total_edges, np.nan, dtype=np.float32)
    avs_dist_m = np.full(total_edges, np.nan, dtype=np.float32)

    k = 0
    for fid in fids:
        src_idx = fid_to_idx[fid]
        for e in graph.edges.get(fid, []):
            tgt_idx = fid_to_idx.get(e.target_id)
            if tgt_idx is None:
                continue
            src[k] = src_idx
            dst[k] = tgt_idx
            relation[k] = _RELATION_TO_CODE.get(e.relation, 0)
            cent_dir[k] = _cardinal_code(e.centroid_direction)
            avs_dir[k] = _cardinal_code(e.avs_direction)
            if e.avs_confidence is not None:
                avs_conf[k] = float(e.avs_confidence)
            if e.centroid_distance_m is not None:
                cent_dist_m[k] = float(e.centroid_distance_m)
            if e.overlap_fraction is not None:
                overlap_frac[k] = float(e.overlap_fraction)
            if e.avs_distance_m is not None:
                avs_dist_m[k] = float(e.avs_distance_m)
            k += 1
    if k < total_edges:
        # A few edges may have been dropped (dangling target_id). Trim.
        src = src[:k]
        dst = dst[:k]
        relation = relation[:k]
        cent_dir = cent_dir[:k]
        avs_dir = avs_dir[:k]
        avs_conf = avs_conf[:k]
        cent_dist_m = cent_dist_m[:k]
        overlap_frac = overlap_frac[:k]
        avs_dist_m = avs_dist_m[:k]

    np.savez(
        f"{path_stem}_graph.npz",
        fids=np.array(fids, dtype=object),
        src=src,
        dst=dst,
        relation=relation,
        cent_dir=cent_dir,
        avs_dir=avs_dir,
        avs_conf=avs_conf,
        cent_dist_m=cent_dist_m,
        overlap_frac=overlap_frac,
        avs_dist_m=avs_dist_m,
        cell_size_m=np.float32(graph.cell_size_m),
        step_index=np.int64(graph.step_index),
        tau=np.float64(graph.tau if graph.tau is not None else np.nan),
        schema_version=np.int32(GRAPH_SCHEMA_VERSION),
    )

    nodes_doc = {fid: _node_to_dict(node) for fid, node in graph.nodes.items()}
    with open(f"{path_stem}_nodes.json", "w") as f:
        _json.dump(nodes_doc, f, separators=(",", ":"))


def save_graph_binary_from_columns(
    *,
    path_stem: str,
    fids: list[str],
    nodes: dict[str, MapObject],
    src: np.ndarray,
    dst: np.ndarray,
    relation: np.ndarray,
    cent_dir: np.ndarray,
    avs_dir: np.ndarray,
    avs_conf: np.ndarray,
    cent_dist_m: np.ndarray,
    overlap_frac: np.ndarray,
    avs_dist_m: np.ndarray,
    cell_size_m: float,
    step_index: int = 0,
    tau: float | None = None,
) -> None:
    """Fast-path writer: persist already-vectorised edge columns directly.

    Sorts every column by ``src`` before writing so the loader can build a
    CSR index with a single ``np.bincount`` (no argsort at load). Also
    writes the CSR offset array alongside the columns so the lazy loader
    skips even the ``bincount`` step.
    """
    src = src.astype(np.int32, copy=False)
    order = np.argsort(src, kind="stable")
    src = src[order]
    dst = dst.astype(np.int32, copy=False)[order]
    relation = relation.astype(np.int8, copy=False)[order]
    cent_dir = cent_dir.astype(np.int8, copy=False)[order]
    avs_dir = avs_dir.astype(np.int8, copy=False)[order]
    avs_conf = avs_conf.astype(np.float32, copy=False)[order]
    cent_dist_m = cent_dist_m.astype(np.float32, copy=False)[order]
    overlap_frac = overlap_frac.astype(np.float32, copy=False)[order]
    avs_dist_m = avs_dist_m.astype(np.float32, copy=False)[order]

    n_nodes = len(fids)
    edge_count = np.bincount(src, minlength=n_nodes).astype(np.int64)
    edge_start = np.zeros(n_nodes, dtype=np.int64)
    if n_nodes > 1:
        edge_start[1:] = np.cumsum(edge_count[:-1])

    np.savez(
        f"{path_stem}_graph.npz",
        fids=np.array(fids, dtype=object),
        src=src,
        dst=dst,
        relation=relation,
        cent_dir=cent_dir,
        avs_dir=avs_dir,
        avs_conf=avs_conf,
        cent_dist_m=cent_dist_m,
        overlap_frac=overlap_frac,
        avs_dist_m=avs_dist_m,
        edge_start=edge_start,
        edge_count=edge_count,
        sorted_by_src=np.bool_(True),
        cell_size_m=np.float32(cell_size_m),
        step_index=np.int64(step_index),
        tau=np.float64(tau if tau is not None else np.nan),
        schema_version=np.int32(GRAPH_SCHEMA_VERSION),
    )
    nodes_doc = {fid: _node_to_dict(node) for fid, node in nodes.items()}
    with open(f"{path_stem}_nodes.json", "w") as f:
        _json.dump(nodes_doc, f, separators=(",", ":"))


class LazyEdgeDict(dict):
    """Dict of ``fid -> list[SpatialEdge]`` that materialises each list on
    first access.

    The underlying dict (what ``dict.__getitem__`` / ``dict.__setitem__``
    see) acts as the materialisation cache. On a miss, the override pulls
    the node's row range from the packed numpy columns, reconstructs the
    ``SpatialEdge`` list, caches it in the dict, and returns it. Callers
    (including ``upsert_detected``) that write via ``edges[fid] = [...]``
    just land in the dict directly and shadow the columns forever.

    Tool-call access patterns (``graph.edges[fid]``) pay only the cost of
    materialising the nodes they actually touch — Cambridge at 301M edges
    loads in under a second because nothing is built until queried.
    """

    def __init__(
        self,
        fids: list[str],
        *,
        src: np.ndarray,
        dst: np.ndarray,
        relation: np.ndarray,
        cent_dir: np.ndarray,
        avs_dir: np.ndarray,
        avs_conf: np.ndarray,
        cent_dist_m: np.ndarray,
        overlap_frac: np.ndarray,
        avs_dist_m: np.ndarray,
        edge_start: np.ndarray,
        edge_count: np.ndarray,
    ) -> None:
        super().__init__()
        self._fids = fids
        self._fid_to_idx = {fid: i for i, fid in enumerate(fids)}
        self._src = src
        self._dst = dst
        self._relation = relation
        self._cent_dir = cent_dir
        self._avs_dir = avs_dir
        self._avs_conf = avs_conf
        self._cent_dist_m = cent_dist_m
        self._overlap_frac = overlap_frac
        self._avs_dist_m = avs_dist_m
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
        # ``.tolist()`` on a numpy slice converts every element to a native
        # Python int/float in one vectorised pass — much cheaper than
        # ``int(np_arr[k])`` per edge. Construct SpatialEdges with native
        # primitives so the dataclass __init__ runs at C speed.
        fids = self._fids
        dst_list = self._dst[start:end].tolist()
        rel_list = self._relation[start:end].tolist()
        cent_dir_list = self._cent_dir[start:end].tolist()
        avs_dir_list = self._avs_dir[start:end].tolist()
        avs_conf_list = self._avs_conf[start:end].tolist()
        cent_dist_list = self._cent_dist_m[start:end].tolist()
        overlap_list = self._overlap_frac[start:end].tolist()
        avs_dist_list = self._avs_dist_m[start:end].tolist()
        relation_map = _CODE_TO_RELATION
        cardinal_map = _CODE_TO_CARDINAL
        isnan = math.isnan
        return [
            SpatialEdge(
                target_id=fids[dst_list[k]],
                relation=relation_map.get(rel_list[k]),
                centroid_direction=(
                    None if cent_dir_list[k] < 0 else cardinal_map.get(cent_dir_list[k])
                ),
                avs_direction=(
                    None if avs_dir_list[k] < 0 else cardinal_map.get(avs_dir_list[k])
                ),
                avs_confidence=(None if isnan(avs_conf_list[k]) else avs_conf_list[k]),
                centroid_distance_m=(
                    None if isnan(cent_dist_list[k]) else cent_dist_list[k]
                ),
                overlap_fraction=(None if isnan(overlap_list[k]) else overlap_list[k]),
                avs_distance_m=(None if isnan(avs_dist_list[k]) else avs_dist_list[k]),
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
        """Iterate the union of baked fids and runtime-added fids.

        Runtime fids land via ``dict.__setitem__`` when ``upsert_detected``
        writes a new edge list; we fold them into iteration here so
        downstream consumers see one uniform graph without having to ask
        whether a node was prebaked or detected.
        """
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


def load_graph_binary(path_stem: str) -> ObjectGraph:
    """Read ``{stem}_graph.npz`` + ``{stem}_nodes.json`` into an ObjectGraph.

    Edges are kept as packed numpy columns and materialised per-node on
    demand via :class:`LazyEdgeDict`. Tool-call access patterns
    (``graph.edges[fid]``) pay cost proportional to the nodes they touch,
    not the full 300M+ edge count.
    """
    npz_path = f"{path_stem}_graph.npz"
    nodes_path = f"{path_stem}_nodes.json"
    # mmap_mode='r' so the 2+ GB edge columns never load into RAM at
    # startup — row-slices are paged in on demand when the resolver
    # queries individual nodes. Cambridge's 7.6 GB graph would otherwise
    # cost ~30+ s and ~8 GB of RAM per process just to import.
    try:
        data = np.load(npz_path, allow_pickle=True, mmap_mode="r")
    except TypeError:
        # Older numpy without mmap_mode for npz archives — fall back to
        # eager load (tiny tiles work fine; citynav mosaics will be slow).
        data = np.load(npz_path, allow_pickle=True)
    with open(nodes_path) as f:
        nodes_doc = _json.load(f)

    fids = [str(x) for x in data["fids"]]
    nodes: dict[str, MapObject] = {fid: _dict_to_node(nodes_doc[fid]) for fid in fids}

    # Schema version is required and must match the current build. The
    # bake on HPC is the canonical producer; every tile in tiles/citynav
    # is rebaked when the schema bumps, and the loader refuses to invent
    # legacy compat. ``./scripts/rebake_citynav.sh`` is the recipe.
    file_schema = int(data["schema_version"]) if "schema_version" in data.files else 0
    if file_schema != GRAPH_SCHEMA_VERSION:
        raise ValueError(
            f"{npz_path} is schema v{file_schema}, expected v{GRAPH_SCHEMA_VERSION}. "
            "Re-bake the tile (scripts/rebake_citynav.sh) and re-pull."
        )

    src = np.asarray(data["src"])
    dst = np.asarray(data["dst"])
    relation = np.asarray(data["relation"])
    cent_dir = np.asarray(data["cent_dir"])
    avs_dir = np.asarray(data["avs_dir"])
    avs_conf = np.asarray(data["avs_conf"])
    cent_dist_m = np.asarray(data["cent_dist_m"])
    overlap_frac = np.asarray(data["overlap_frac"])
    avs_dist_m = np.asarray(data["avs_dist_m"])

    # Tiles baked with ``sorted_by_src=True`` ship the columns already
    # sorted + the CSR offsets, so we can skip argsort + bincount here.
    is_sorted = "sorted_by_src" in data.files and bool(data["sorted_by_src"])
    if is_sorted and "edge_start" in data.files and "edge_count" in data.files:
        edge_start = np.asarray(data["edge_start"]).astype(np.int64, copy=False)
        edge_count = np.asarray(data["edge_count"]).astype(np.int64, copy=False)
    else:
        order = np.argsort(src, kind="stable")
        src = src[order]
        dst = dst[order]
        relation = relation[order]
        cent_dir = cent_dir[order]
        avs_dir = avs_dir[order]
        avs_conf = avs_conf[order]
        cent_dist_m = cent_dist_m[order]
        overlap_frac = overlap_frac[order]
        avs_dist_m = avs_dist_m[order]
        del order
        n_nodes = len(fids)
        edge_count = np.bincount(src, minlength=n_nodes).astype(np.int64)
        edge_start = np.zeros(n_nodes, dtype=np.int64)
        if n_nodes > 1:
            edge_start[1:] = np.cumsum(edge_count[:-1])

    edges = LazyEdgeDict(
        fids,
        src=src,
        dst=dst,
        relation=relation,
        cent_dir=cent_dir,
        avs_dir=avs_dir,
        avs_conf=avs_conf,
        cent_dist_m=cent_dist_m,
        overlap_frac=overlap_frac,
        avs_dist_m=avs_dist_m,
        edge_start=edge_start,
        edge_count=edge_count,
    )

    if "cell_size_m" not in data.files:
        raise ValueError(
            f"{npz_path} has no cell_size_m. Re-bake the tile via "
            "scripts/rebake_citynav_local.sh."
        )
    cell_size_m_val = float(np.asarray(data["cell_size_m"]).item())
    graph = ObjectGraph(nodes=nodes, edges=edges, cell_size_m=cell_size_m_val)
    step_index = int(data["step_index"]) if "step_index" in data.files else 0
    tau_arr = data["tau"] if "tau" in data.files else None
    graph.step_index = step_index
    if tau_arr is not None:
        tau_val = float(tau_arr)
        graph.tau = None if np.isnan(tau_val) else tau_val
    for fid, node in nodes.items():
        graph.objects_by_class.setdefault(node.class_name, {})[fid] = node
    return graph


# ---------------------------------------------------------------------------
# Public I/O entry points
# ---------------------------------------------------------------------------


def _prebake_evidence_to_dict(ev) -> dict:
    """Serialise a ``PrebakeEvidence`` instance for ``prebake_evidence.json``.

    Sets are written as sorted lists so the file is diffable across runs.
    Embeddings stay capped at the in-memory cap because the fold helper
    enforces it on entry. ``per_track`` carries the lifecycle ledger that
    the lazy-revoke path subtracts from the aggregate.
    """
    return {
        "confidence_sum": float(ev.confidence_sum),
        "observation_count": int(ev.observation_count),
        "attributes": {
            str(k): {str(val): int(cnt) for val, cnt in v.items()}
            for k, v in ev.attributes.items()
        },
        "embeddings": [[float(x) for x in e] for e in ev.embeddings],
        "track_ids": sorted(str(t) for t in ev.track_ids),
        "evidence_refs": [str(r) for r in ev.evidence_refs],
        "first_seen_t": (None if ev.first_seen_t is None else float(ev.first_seen_t)),
        "last_seen_t": (None if ev.last_seen_t is None else float(ev.last_seen_t)),
        "per_track": {
            str(tid): _track_contribution_to_dict(c) for tid, c in ev.per_track.items()
        },
    }


def _track_contribution_to_dict(c) -> dict:
    return {
        "confidence_sum_added": float(c.confidence_sum_added),
        "observation_count_added": int(c.observation_count_added),
        "attribute_increments": {
            str(k): {str(v): int(n) for v, n in (vc or {}).items()}
            for k, vc in c.attribute_increments.items()
        },
        "evidence_refs_added": [str(r) for r in c.evidence_refs_added],
        "embeddings_added_count": int(c.embeddings_added_count),
        "first_added_t": (None if c.first_added_t is None else float(c.first_added_t)),
        "last_added_t": (None if c.last_added_t is None else float(c.last_added_t)),
    }


def _dict_to_track_contribution(d: dict):
    from worlds.sws.graph.runtime import TrackContribution

    return TrackContribution(
        confidence_sum_added=float(d.get("confidence_sum_added", 0.0)),
        observation_count_added=int(d.get("observation_count_added", 0)),
        attribute_increments={
            str(k): {str(v): int(n) for v, n in (vc or {}).items()}
            for k, vc in (d.get("attribute_increments") or {}).items()
        },
        evidence_refs_added=[str(r) for r in (d.get("evidence_refs_added") or [])],
        embeddings_added_count=int(d.get("embeddings_added_count", 0)),
        first_added_t=(
            None if d.get("first_added_t") is None else float(d["first_added_t"])
        ),
        last_added_t=(
            None if d.get("last_added_t") is None else float(d["last_added_t"])
        ),
    )


def _dict_to_prebake_evidence(d: dict):
    from worlds.sws.graph.runtime import PrebakeEvidence

    return PrebakeEvidence(
        confidence_sum=float(d.get("confidence_sum", 0.0)),
        observation_count=int(d.get("observation_count", 0)),
        attributes={
            str(k): {str(val): int(cnt) for val, cnt in (v or {}).items()}
            for k, v in (d.get("attributes") or {}).items()
        },
        embeddings=[[float(x) for x in e] for e in (d.get("embeddings") or [])],
        track_ids={str(t) for t in (d.get("track_ids") or [])},
        evidence_refs=[str(r) for r in (d.get("evidence_refs") or [])],
        first_seen_t=(
            None if d.get("first_seen_t") is None else float(d["first_seen_t"])
        ),
        last_seen_t=(None if d.get("last_seen_t") is None else float(d["last_seen_t"])),
        per_track={
            str(tid): _dict_to_track_contribution(cd)
            for tid, cd in (d.get("per_track") or {}).items()
        },
    )


def _save_prebake_evidence_sidecar(graph: ObjectGraph, path_stem: str) -> None:
    """Write ``{stem}_prebake_evidence.json`` iff the sidecar is non-empty."""
    bucket = graph.__dict__.get("_prebake_evidence") or {}
    if not bucket:
        return
    doc = {fid: _prebake_evidence_to_dict(ev) for fid, ev in bucket.items()}
    with open(f"{path_stem}_prebake_evidence.json", "w") as f:
        _json.dump(doc, f, separators=(",", ":"))


def _load_prebake_evidence_sidecar(graph: ObjectGraph, path_stem: str) -> None:
    """Read ``{stem}_prebake_evidence.json`` if present; silent on absence."""
    path = f"{path_stem}_prebake_evidence.json"
    if not os.path.exists(path):
        return
    with open(path) as f:
        doc = _json.load(f)
    if not isinstance(doc, dict) or not doc:
        return
    from worlds.sws.graph.runtime import get_prebake_evidence

    bucket = get_prebake_evidence(graph)
    for fid, d in doc.items():
        if not isinstance(d, dict):
            continue
        bucket[str(fid)] = _dict_to_prebake_evidence(d)


def save_graph(graph: ObjectGraph, path_stem: str) -> None:
    """Write the graph to disk in the binary format.

    When ``build_object_graph`` took the GPU columnar path the
    ``SpatialEdge`` objects were never materialised — instead the
    prebuilt numpy columns sit on ``graph._edge_columns``. We use those
    directly to write the binary form without reconstructing
    ``SpatialEdge`` objects first.
    """
    columns = graph.__dict__.get("_edge_columns")
    if columns is not None:
        save_graph_binary_from_columns(
            path_stem=path_stem,
            fids=columns["fids"],
            nodes=graph.nodes,
            src=columns["src"],
            dst=columns["dst"],
            relation=columns["relation"],
            cent_dir=columns["cent_dir"],
            avs_dir=columns["avs_dir"],
            avs_conf=columns["avs_conf"],
            cent_dist_m=columns["cent_dist_m"],
            overlap_frac=columns["overlap_frac"],
            avs_dist_m=columns["avs_dist_m"],
            cell_size_m=float(graph.cell_size_m),
            step_index=graph.step_index,
            tau=graph.tau,
        )
        _save_prebake_evidence_sidecar(graph, path_stem)
        return
    save_graph_binary(graph, path_stem)
    _save_prebake_evidence_sidecar(graph, path_stem)


def load_graph(path_stem: str) -> ObjectGraph:
    """Load the graph. Prefers the binary format, falls back to JSON."""
    npz_path = f"{path_stem}_graph.npz"
    nodes_path = f"{path_stem}_nodes.json"
    json_path = f"{path_stem}_graph.json"

    if os.path.exists(npz_path) and os.path.exists(nodes_path):
        graph = load_graph_binary(path_stem)
        _load_prebake_evidence_sidecar(graph, path_stem)
        return graph

    if os.path.exists(json_path):
        with open(json_path) as f:
            graph = deserialize_graph(_json.load(f))
        _load_prebake_evidence_sidecar(graph, path_stem)
        return graph

    # Legacy sidecar: npz without nodes.json used to carry arrays only; we
    # surface nodes from the per-tile features.json in that case, but that
    # schema is handled by downstream callers (``bake_graphs.py``). Here
    # we simply signal absence.
    raise FileNotFoundError(
        f"No graph sidecar at {npz_path}, {nodes_path}, or {json_path}"
    )


def concat_graphs(graphs: list[ObjectGraph]) -> ObjectGraph:
    """Merge multiple per-block ``ObjectGraph`` instances into one.

    Used by the CityNav full-map runner when the monolithic ``<city>_graph.npz``
    is too large to load and the per-block graphs add up to a manageable
    total. Node ids that collide across inputs are disambiguated with a
    ``__b<idx>`` suffix; edges are rewritten to follow the rename. Returns
    a fresh ``ObjectGraph`` with ``step_index=0`` and ``tau`` = max of
    inputs (or None).
    """
    from dataclasses import replace

    if not graphs:
        raise ValueError("concat_graphs requires at least one input graph")
    cell_sizes = {float(g.cell_size_m) for g in graphs}
    if len(cell_sizes) > 1:
        raise ValueError(
            f"concat_graphs inputs have mismatched cell_size_m values: "
            f"{sorted(cell_sizes)}"
        )
    cell_size_m = next(iter(cell_sizes))

    seen: set[str] = set()
    rewrites: list[dict[str, str]] = []
    for i, g in enumerate(graphs):
        rw: dict[str, str] = {}
        for fid in g.nodes:
            if fid in seen:
                new_id = f"{fid}__b{i}"
                k = 1
                while new_id in seen:
                    new_id = f"{fid}__b{i}_{k}"
                    k += 1
                rw[fid] = new_id
                seen.add(new_id)
            else:
                seen.add(fid)
        rewrites.append(rw)

    merged_nodes: dict[str, MapObject] = {}
    merged_edges: dict[str, list[SpatialEdge]] = {}
    for g, rw in zip(graphs, rewrites):
        for fid, node in g.nodes.items():
            new_fid = rw.get(fid, fid)
            merged_nodes[new_fid] = (
                node if new_fid == fid else replace(node, id=new_fid)
            )
        for fid in g.nodes:
            new_fid = rw.get(fid, fid)
            edges = g.edges.get(fid, [])
            if not edges:
                continue
            new_edges: list[SpatialEdge] = []
            for edge in edges:
                tgt_new = rw.get(edge.target_id, edge.target_id)
                if tgt_new == edge.target_id:
                    new_edges.append(edge)
                else:
                    new_edges.append(replace(edge, target_id=tgt_new))
            merged_edges[new_fid] = new_edges

    merged = ObjectGraph(
        nodes=merged_nodes, edges=merged_edges, cell_size_m=cell_size_m
    )
    merged.step_index = 0
    taus = [g.tau for g in graphs if g.tau is not None]
    merged.tau = max(taus) if taus else None
    for fid, node in merged_nodes.items():
        merged.objects_by_class.setdefault(node.class_name, {})[fid] = node
    return merged
