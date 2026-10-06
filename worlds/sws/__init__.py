"""Structured World State (SWS): the object graph G=(O,E) the paper reasons over.

Nodes are OSM-prior + runtime-detection features; edges are spatial relations.
Open first: ``graph/model.py`` (``ObjectGraph``/``MapObject``/``SpatialEdge``,
``WorldState``), ``graph/runtime.py`` (prior seeding + runtime detection merge),
``graph/provenance.py`` (prior / prior-confirmed / runtime tags).
``osm_prior.py`` files each OSM row under its node class;
``benchmarks/citynav/bake_osm_tiles.py`` bakes the graph from the OSM tile rows;
``scene.py`` holds the ``LabelMask`` tile primitive and its sidecar I/O.
"""

from worlds.sws.graph import ObjectGraph, MapObject, SpatialEdge
from worlds.sws.graph.model import GridDomain, WorldState
from worlds.sws.scene import LabelMask

__all__ = [
    "GridDomain",
    "LabelMask",
    "MapObject",
    "ObjectGraph",
    "SpatialEdge",
    "WorldState",
]
