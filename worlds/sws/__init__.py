"""Structured World State (SWS): the object graph G=(O,E) the paper reasons over.

Nodes are OSM-prior + runtime-detection features; edges are spatial relations.
Open first: ``graph/model.py`` (``ObjectGraph``/``MapObject``/``SpatialEdge``),
``graph/runtime.py`` (runtime detection merge and the prior's colour read),
``graph/provenance.py`` (prior / prior-confirmed / runtime tags).
``osm_prior.py`` files each OSM row under its node class;
``benchmarks/citynav/bake_osm_tiles.py`` groups the OSM tile rows the graph is built from.
"""
