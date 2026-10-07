"""How an OpenStreetMap prior row becomes a node class of the world state.

Each tags-verbatim OSM row files under one of nine categories by its tag
family (:func:`category_of`); the categories are the graph's class names.
"""

from __future__ import annotations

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
    """The category a tags-verbatim OSM row files under; first match wins
    (a ``building=*`` row with ``parking=*`` is a building)."""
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
