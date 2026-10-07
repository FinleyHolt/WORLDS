"""Structured World State (SWS): the object graph G=(O,E) the paper reasons over.

Nodes are OSM-prior + runtime-detection features; edges are spatial relations.
Open first: ``graph/model.py`` (``ObjectGraph``/``MapObject``/``SpatialEdge``,
``WorldState``), ``graph/runtime.py`` (runtime detection merge and the prior's colour read),
``graph/provenance.py`` (prior / prior-confirmed / runtime tags).
``osm_prior.py`` files each OSM row under its node class;
``benchmarks/citynav/bake_osm_tiles.py`` bakes the graph from the OSM tile rows.
"""

from worlds.sws.graph import ObjectGraph, MapObject, SpatialEdge
from worlds.sws.graph.model import GridDomain, WorldState

__all__ = [
    "GridDomain",
    "MapObject",
    "ObjectGraph",
    "SpatialEdge",
    "WorldState",
]
