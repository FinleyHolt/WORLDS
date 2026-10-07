"""Feature graph construction from tile features.

Computes three topological primitives between features (contains,
overlaps, and adjacent) from their footprints, through the same sparse
cell walk the runtime upsert uses (:mod:`worlds.sws.graph.edge_ops`).
"""

from __future__ import annotations

import logging

import numpy as np
from worlds.sws.spatial import compute_orientation as _compute_orientation

from worlds.sws.graph.edge_ops import sparse_edges_for_rows
from worlds.sws.graph.mask_cache import attach_mask_cache
from worlds.sws.graph.model import (
    ObjectGraph,
    MapObject,
)
from worlds.sws.graph.runtime_edges import apply_edge_columns

# Keys in the ``features`` dict that carry non-feature metadata (not a
# list of OSM features). Every reader of a features dict skips them.
NON_FEATURE_KEYS: frozenset[str] = frozenset(
    {"bbox", "georef", "_tile_name", "nlcd_zones"}
)


def _extract_tags(feat: dict) -> dict[str, str]:
    """The feature's string tags minus a blocklist of noise keys and prefixes,
    so the model sees every other OSM tag."""
    _SKIP_KEYS = {
        "cells",
        "cell",
        "centroid_row",
        "centroid_col",
        "centroid_lat",
        "centroid_lon",
        "lat",
        "lon",
        "orientation",
        "name",  # stored separately on MapObject
        # CityRefer's object-record fields: the answer key's, never a node's.
        "descriptions",
        "cityref_id",
        "object_type",
        "altitude_m",
        "height_m",
    }
    _BLOCK_PREFIXES = (
        "tiger_",
        "addr_",
        "turn_lanes",
        "lanes_",
        "cycleway_",
        "parking_",
        "sidewalk_",
        "payment_",
        "contact_",
        "brand_",
        "operator_",
        "heritage_",
        "nrhp_",
        "check_date",
        "source_",
        "gnis_",
        "coa_",
        "name_",
        "opening_hours",
        "maxspeed_",
        "maxheight_",
        "maxweight_",
        "diet_",
        "generator_",
        "building_",
        "roof_",
    )
    _BLOCK_EXACT = {
        "group",
        "pois",
        "source_geometry",
        "source",
        "fixme",
        "note",
        "survey_point",
        "wikidata",
        "wikimedia_commons",
        "wikipedia",
        "phone",
        "fax",
        "email",
        "website",
        "website_menu",
        "image",
        "smoking",
        "internet_access",
        "internet_access_fee",
        "indoor_seating",
        "outdoor_seating",
        "lgbtq",
        "rooms",
        "beds",
        "min_age",
        "max_age",
        "lane_markings",
        "oneway_bicycle",
    }

    tags: dict[str, str] = {}
    for key, val in feat.items():
        if val is None or key in _SKIP_KEYS or key in _BLOCK_EXACT:
            continue
        if any(key.startswith(p) for p in _BLOCK_PREFIXES):
            continue
        if isinstance(val, str):
            tags[key] = val
        elif isinstance(val, list):
            unique = sorted({v for v in val if isinstance(v, str) and v})
            if unique:
                tags[key] = ",".join(unique)
    return tags


def _get_cells(feat: dict) -> list[list[int]]:
    """Get cell coordinates from a feature."""
    if "cells" in feat:
        return feat["cells"]
    if "cell" in feat:
        return [feat["cell"]]
    return []


def _compute_bbox(cells: list[list[int]]) -> tuple[int, int, int, int]:
    """Compute bounding box from cell list."""
    arr = np.array(cells)
    return (
        int(arr[:, 0].min()),
        int(arr[:, 1].min()),
        int(arr[:, 0].max()),
        int(arr[:, 1].max()),
    )


def _build_node(
    fid: str, class_name: str, feat: dict
) -> MapObject | None:
    """Build a MapObject from a feature dict. Returns None if no cells."""
    cells = _get_cells(feat)
    if not cells:
        return None

    arr = np.array(cells)

    # Use precomputed centroid if available
    if "centroid_row" in feat and "centroid_col" in feat:
        centroid = (int(round(feat["centroid_row"])), int(round(feat["centroid_col"])))
    else:
        centroid = (int(round(arr[:, 0].mean())), int(round(arr[:, 1].mean())))

    angle, confidence = _compute_orientation(arr[:, 0], arr[:, 1])
    tags = _extract_tags(feat)

    return MapObject(
        id=fid,
        class_name=class_name,
        name=feat.get("name"),
        tags=tags,
        centroid=centroid,
        bbox=_compute_bbox(cells),
        cell_count=len(cells),
        orientation=angle,
        orientation_confidence=confidence,
    )


def build_object_graph(
    features: dict,
    *,
    cell_size_m: float,
    grid_shape: tuple[int, int],
) -> ObjectGraph:
    """The spatial relationship graph of a features.json dict, with its
    ``contains`` / ``overlaps`` / ``adjacent`` edges and the mask cache a
    runtime upsert extends attached; proximity is answered at query time
    by ``ObjectGraph.proximity``.
    """
    nodes: dict[str, MapObject] = {}
    for class_name, feats in features.items():
        if class_name in NON_FEATURE_KEYS:
            continue
        if not isinstance(feats, list):
            continue
        for i, feat in enumerate(feats):
            if not isinstance(feat, dict):
                continue
            fid = f"{class_name}_{i}"
            node = _build_node(fid, class_name, feat)
            if node is not None:
                if class_name == "buildings" and not node.name:
                    node.name = f"Building [{fid}]"
                # ``_extract_tags`` withholds the OSM ``source=`` tag; the
                # prior's own provenance channel rides the same key.
                if "source" in feat:
                    node.tags["source"] = str(feat["source"])
                nodes[fid] = node

    graph = ObjectGraph(
        nodes=nodes,
        edges={fid: [] for fid in nodes},
        cell_size_m=float(cell_size_m),
    )
    # Walking the rows last to first emits each pair from its lower row
    # (src < dst), which fixes the centroid direction of pairs whose
    # centroids coincide; the lexsort then puts every forward edge
    # (src < dst) first in (i, j) order, then every reverse edge in the same
    # pair order.
    cache = attach_mask_cache(graph, grid_shape, features=features)
    columns = sparse_edges_for_rows(
        index=cache._cell_index,
        rows=np.arange(len(cache.fids))[::-1],
        centroids=cache.centroids,
        cell_counts=cache.cell_counts,
        cell_size_m=float(cell_size_m),
    )
    s, d = columns["src"].astype(np.int64), columns["dst"].astype(np.int64)
    order = np.lexsort((np.maximum(s, d), np.minimum(s, d), s > d))
    apply_edge_columns(graph, cache, {k: v[order] for k, v in columns.items()})
    logging.info("Graph complete: %d nodes, %d edges", len(nodes), int(order.size))
    return graph
