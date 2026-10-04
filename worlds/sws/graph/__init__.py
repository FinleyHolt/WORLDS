"""Feature graph: spatial relationship model, I/O, and construction."""

from worlds.sws.graph.io import (
    load_graph,
    save_graph,
)
from worlds.sws.graph.mask_cache import (
    MaskCache,
    attach_mask_cache,
    build_mask_cache,
    get_mask_cache,
    load_mask_cache,
    save_mask_cache,
)
from worlds.sws.graph.model import (
    ObjectGraph,
    MapObject,
    SpatialEdge,
)
from worlds.sws.graph.runtime import (
    upsert_detected,
    upsert_prior_percept,
    upsert_detected_batch,
    upsert_tracked_detected,
    upsert_tracked_detected_batch,
)

__all__ = [
    "MaskCache",
    "MapObject",
    "ObjectGraph",
    "SpatialEdge",
    "attach_mask_cache",
    "build_mask_cache",
    "build_object_graph",
    "get_mask_cache",
    "load_graph",
    "load_mask_cache",
    "save_mask_cache",
    "save_graph",
    "upsert_detected",
    "upsert_prior_percept",
    "upsert_detected_batch",
    "upsert_tracked_detected",
    "upsert_tracked_detected_batch",
]


def build_object_graph(
    features: dict,
    *,
    cell_size_m: float,
    grid_shape: tuple[int, int] = (400, 400),
) -> ObjectGraph:
    """Build a spatial relationship graph from features.json data.

    Lazy import to avoid pulling scipy/cupy at package load time.
    """
    from worlds.sws.graph.builder import build_object_graph as _build

    return _build(features, cell_size_m=cell_size_m, grid_shape=grid_shape)
