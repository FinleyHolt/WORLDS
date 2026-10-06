"""How an OpenStreetMap prior row becomes a node class of the world state.

The prior is tags-verbatim OSM rows. Each row files under one of nine
categories by its tag family (:func:`category_of`); the categories are the
graph's class names (``build_object_graph`` takes one row list per
category), which ``search_features`` resolves ``category=`` against and the
prompts name. :func:`scene_from_features` is the prior's scene: one label
mask per category.
"""

from __future__ import annotations

import numpy as np

from worlds.sws.scene import LabelMask

#: The category keys the tools and prompts name; ``search_features`` resolves
#: ``category=`` against these as graph class names.
CATEGORIES: tuple[str, ...] = (
    "buildings",
    "roads",
    "water",
    "parking",
    "natural",
    "man_made",
    "leisure",
    "landuse",
    "pois",
)


def category_of(row: dict) -> str:
    """The category a tags-verbatim OSM row files under, by tag family.

    First match wins, in the order listed: a ``building=*`` row that also
    carries ``parking=*`` is a building.
    """
    if "building" in row:
        return "buildings"
    if "highway" in row:
        return "roads"
    if row.get("natural") == "water" or "waterway" in row or "water" in row:
        return "water"
    if row.get("amenity") == "parking" or "parking" in row:
        return "parking"
    if "natural" in row:
        return "natural"
    if "man_made" in row:
        return "man_made"
    if "leisure" in row:
        return "leisure"
    if "landuse" in row:
        return "landuse"
    return "pois"


def split_by_category(rows: list[dict]) -> dict[str, list[dict]]:
    """Group rows into ``{category: [row, ...]}``, source order kept."""
    out: dict[str, list[dict]] = {}
    for row in rows:
        out.setdefault(category_of(row), []).append(row)
    return out


def scene_from_features(
    features: dict[str, list[dict]], grid_shape: tuple[int, int]
) -> list[LabelMask]:
    """One label mask per category: the cells of every row filed under it.
    A category with no row, or whose rows cover no cell, has no mask."""
    H, W = grid_shape
    scene: list[LabelMask] = []
    for cat in CATEGORIES:
        rows = features.get(cat) or []
        if not rows:
            continue
        mask = np.zeros((H, W), dtype=bool)
        for row in rows:
            for r, c in row.get("cells") or []:
                if 0 <= r < H and 0 <= c < W:
                    mask[r, c] = True
        if mask.any():
            scene.append(LabelMask(label=cat, mask=mask, source="osm"))
    return scene
