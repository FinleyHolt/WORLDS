"""Structured World State (SWS): the object graph G=(O,E) the paper reasons over.

Nodes are OSM-prior + runtime-detection features; edges are spatial relations.
Open first: ``graph/model.py`` (``ObjectGraph``/``MapObject``/``SpatialEdge``,
``WorldState``), ``graph/runtime.py`` (prior seeding + runtime detection merge),
``graph/provenance.py`` (prior / prior-confirmed / runtime tags).
``worlds/bench/bake_osm_tiles.py`` bakes the graph from the OSM tile rows;
``scene.py`` holds the ``LabelMask`` tile primitive.
"""

from worlds.sws.graph import ObjectGraph, MapObject, SpatialEdge
from worlds.sws.graph.model import (
    GeoreferencingTransform,
    GridDomain,
    WorldState,
)
from worlds.sws.scene import (
    LabelMask,
    scene_to_label_code_grid,
)

__all__ = [
    "GeoreferencingTransform",
    "GridDomain",
    "LabelMask",
    "MapObject",
    "ObjectGraph",
    "SpatialEdge",
    "WorldState",
    "scene_to_label_code_grid",
]
