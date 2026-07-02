"""OSM FeatureStore — query interface over bake_tiles features.json.

Wraps the raw JSON dict and exposes name-based, type-based, attribute-based,
and POI lookups that return cell lists compatible with resolve_location_hints().
"""

from __future__ import annotations

import re

# Mapping from NL feature type keywords to OSM highway tag values
_FEATURE_TYPE_TO_HIGHWAY = {
    "trail": {"footway", "path", "track", "cycleway"},
    "path": {"footway", "path", "track", "cycleway"},
    "footpath": {"footway", "path"},
    "highway": {"primary", "secondary", "trunk", "motorway"},
    "primary": {"primary"},
    "secondary": {"secondary"},
    "track": {"track"},
    "residential": {"residential"},
    "service": {"service"},
}

# Mapping from NL feature type keywords to OSM waterway tag values
_FEATURE_TYPE_TO_WATERWAY = {
    "river": {"river"},
    "stream": {"stream"},
    "canal": {"canal"},
    "creek": {"stream"},
}


class FeatureStore:
    """Query interface over the sidecar features.json from bake_tiles.

    Wraps the raw JSON dict and exposes name-based, type-based, and POI
    lookups that return cell lists compatible with resolve_location_hints().

    Parameters
    ----------
    data : dict or None
        The parsed features.json dict.  If None, all queries return empty.
    """

    def __init__(self, data: dict | None):
        self._data = data or {}

    @property
    def available(self) -> bool:
        return bool(self._data)

    # Generic terrain terms → feature category. "the lake" → all water features.
    _GENERIC_CATEGORY = {
        "lake": "water",
        "pond": "water",
        "river": "water",
        "creek": "water",
        "stream": "water",
        "canal": "water",
        "water": "water",
        "road": "roads",
        "street": "roads",
        "highway": "roads",
        "path": "roads",
        "trail": "roads",
        "building": "buildings",
        "house": "buildings",
    }

    def find_by_name(
        self, name: str, threshold: float = 0.6, return_score: bool = False
    ):
        """Resolve a place reference to map cells.

        Resolution order (first match wins):
        1. **Fuzzy name match** — proper names against roads, water, buildings,
           POIs.  Tries both the full query and the bare term (stripped of "the")
           so "the lake" can match "Lady Bird Lake" via substring.
        2. **Category fallback** — "the lake" → all water cells, only if no
           named feature matched.  Prevents generic terms from hiding specific
           features that exist on the tile.

        Returns the cell list of the best match, or None.
        """
        if not self._data or not name:
            return (None, 0.0) if return_score else None

        query = name.lower().strip()
        bare = query.removeprefix("the ").strip()

        # 1. Fuzzy name match against all named features.
        #    Try both the full query and the bare term (e.g. "lake" from
        #    "the lake") so substring matching can find "Lady Bird Lake".
        best_score = 0.0
        best_cells = None
        best_name: str | None = None

        queries = [query]
        if bare != query:
            queries.append(bare)

        for q in queries:
            for category in ("roads", "water", "buildings"):
                for feat in self._data.get(category, []):
                    fname = feat.get("name")
                    if fname is None:
                        continue
                    score = _fuzzy_score(q, fname.lower())
                    if score > best_score:
                        best_score = score
                        best_name = fname
                        best_cells = list(feat.get("cells", []))
                    elif (
                        score == best_score
                        and best_cells is not None
                        and fname == best_name
                    ):
                        best_cells.extend(feat.get("cells", []))

            for poi in self._data.get("pois", []):
                pname = poi.get("name")
                if pname is None:
                    continue
                score = _fuzzy_score(q, pname.lower())
                if score > best_score:
                    best_score = score
                    best_cells = [poi["cell"]] if poi.get("cell") else None

        if best_score >= threshold and best_cells:
            return (best_cells, best_score) if return_score else best_cells

        # 2. Category fallback — generic terrain terms resolve to entire category
        category = self._GENERIC_CATEGORY.get(bare)
        if category:
            cells = []
            for feat in self._data.get(category, []):
                cells.extend(feat.get("cells", []))
            if cells:
                return (cells, threshold) if return_score else cells

        return (None, 0.0) if return_score else None

    def suggest_similar(self, query: str, top_n: int = 5) -> list[str]:
        """Return up to top_n named features sorted by fuzzy score (descending).

        Searches roads, water, buildings, POIs. Returns names only (no cells).
        Used for clarification prompts when find_by_name() returns None.
        """
        if not self._data or not query:
            return []

        q = query.lower().strip()
        scored: list[tuple[float, str]] = []
        seen: set[str] = set()

        for category in ("roads", "water", "buildings"):
            for feat in self._data.get(category, []):
                name = feat.get("name")
                if not name or name in seen:
                    continue
                seen.add(name)
                score = _fuzzy_score(q, name.lower())
                if score >= 0.2:
                    scored.append((score, name))

        for poi in self._data.get("pois", []):
            name = poi.get("name")
            if not name or name in seen:
                continue
            seen.add(name)
            score = _fuzzy_score(q, name.lower())
            if score >= 0.2:
                scored.append((score, name))

        scored.sort(key=lambda x: -x[0])
        return [name for _, name in scored[:top_n]]

    def find_building(
        self, query: str, threshold: float = 0.6
    ) -> list[list[int]] | None:
        """Fuzzy-match building by name. Returns cell list or None."""
        if not self.available:
            return None
        best_score, best_cells = 0.0, None
        q = query.lower().strip()
        for bldg in self._data.get("buildings", []):
            name = bldg.get("name")
            if not name:
                continue
            score = _fuzzy_score(q, name.lower())
            if score > best_score and score >= threshold:
                best_score, best_cells = score, bldg["cells"]
        return best_cells

    def find_by_type(self, feature_type: str) -> list[list[int]] | None:
        """Filter features by OSM type (e.g., 'trail', 'river', 'primary').

        Returns merged cell list of all matching features, or None.
        """
        if not self._data or not feature_type:
            return None

        ft = feature_type.lower().strip()
        cells = []

        # Check road types
        highway_tags = _FEATURE_TYPE_TO_HIGHWAY.get(ft)
        if highway_tags:
            for road in self._data.get("roads", []):
                if road.get("highway") in highway_tags:
                    cells.extend(road.get("cells", []))

        # Check waterway types
        waterway_tags = _FEATURE_TYPE_TO_WATERWAY.get(ft)
        if waterway_tags:
            for water in self._data.get("water", []):
                if water.get("waterway") in waterway_tags:
                    cells.extend(water.get("cells", []))

        # Check landuse types
        for lu in self._data.get("landuse", []):
            if lu.get("landuse") == ft:
                cells.extend(lu.get("cells", []))

        return cells if cells else None

    # Keys internal to FeatureStore processing — not OSM attributes.
    _SKIP_KEYS = {"cells", "centroid_row", "centroid_col", "orientation", "group"}

    def find_by_attributes(
        self, search_terms: list[str] | None, threshold: float = 0.5
    ) -> list[dict] | None:
        """Scan all features for OSM attribute matches against search terms.

        For each feature across roads, water, buildings, and POIs, scores how
        many search terms appear (case-insensitive substring) in any attribute
        key or value.

        Returns matches sorted by score descending, or None if nothing
        exceeds the threshold.
        """
        if not self._data or not search_terms:
            return None

        terms = [t.lower() for t in search_terms]
        n_terms = len(terms)
        matches = []

        for category in ("roads", "water", "buildings"):
            for feat in self._data.get(category, []):
                score = self._score_feature(feat, terms, n_terms)
                if score >= threshold:
                    matches.append(
                        {
                            "cells": feat.get("cells", []),
                            "centroid_row": feat.get("centroid_row"),
                            "centroid_col": feat.get("centroid_col"),
                            "score": score,
                            "name": feat.get("name"),
                            "category": category,
                            "_feat": feat,
                        }
                    )

        for poi in self._data.get("pois", []):
            score = self._score_feature(poi, terms, n_terms)
            if score >= threshold:
                cell = poi.get("cell")
                matches.append(
                    {
                        "cells": [cell] if cell else [],
                        "centroid_row": cell[0] if cell else None,
                        "centroid_col": cell[1] if cell else None,
                        "score": score,
                        "name": poi.get("name"),
                        "category": "pois",
                        "_feat": poi,
                    }
                )

        if not matches:
            return None

        matches.sort(key=lambda m: -m["score"])
        return matches

    def _score_feature(self, feat: dict, terms: list[str], n_terms: int) -> float:
        """Score a feature by fraction of search terms found in its attributes."""
        matched = 0
        for term in terms:
            for key, value in feat.items():
                if key in self._SKIP_KEYS:
                    continue
                if term in key.lower():
                    matched += 1
                    break
                val_str = str(value).lower()
                if term in val_str:
                    matched += 1
                    break
        return matched / n_terms if n_terms > 0 else 0.0

    def find_poi(self, query: str, threshold: float = 0.5) -> list[int] | None:
        """Find a POI by name or amenity/shop type.

        Returns [row, col] of the best match, or None.
        """
        if not self._data or not query:
            return None

        q = query.lower().strip()
        best_score = 0.0
        best_cell = None

        for poi in self._data.get("pois", []):
            # Try name match
            pname = poi.get("name")
            if pname:
                score = _fuzzy_score(q, pname.lower())
                if score > best_score:
                    best_score = score
                    best_cell = poi.get("cell")

            # Try amenity/shop type match
            for tag_key in ("amenity", "shop"):
                tag_val = poi.get(tag_key)
                if tag_val and tag_val.lower() == q:
                    return poi.get("cell")

        if best_score >= threshold and best_cell:
            return best_cell
        return None


_STREET_ABBREVS = {
    "st": "street",
    "ave": "avenue",
    "blvd": "boulevard",
    "rd": "road",
    "dr": "drive",
    "ln": "lane",
    "ct": "court",
    "pl": "place",
    "cir": "circle",
    "hwy": "highway",
    "pkwy": "parkway",
}


def _normalize_street(text: str) -> str:
    """Expand common street suffix abbreviations so fuzzy matching works."""
    tokens = text.split()
    if tokens and tokens[-1] in _STREET_ABBREVS:
        tokens[-1] = _STREET_ABBREVS[tokens[-1]]
    return " ".join(tokens)


def _fuzzy_score(query: str, candidate: str) -> float:
    """Simple fuzzy matching score between two strings.

    Uses substring containment + length ratio for a fast, dependency-free
    approximation.  Returns a float in [0, 1].

    Word-boundary substring matches score higher than mid-word matches
    so "lake" prefers "Lady Bird Lake" over "Slake Cafe".
    """
    # Expand street abbreviations so "south 1st st" matches "south 1st street"
    query = _normalize_street(query)
    candidate = _normalize_street(candidate)

    if query == candidate:
        return 1.0
    if query in candidate or candidate in query:
        shorter = min(len(query), len(candidate))
        longer = max(len(query), len(candidate))
        # Check if the shorter string appears at a word boundary
        short, long = (
            (query, candidate) if len(query) <= len(candidate) else (candidate, query)
        )
        if re.search(r"\b" + re.escape(short) + r"\b", long):
            return 0.7 + 0.3 * (shorter / longer) if longer > 0 else 0.0
        # Mid-word substring (e.g. "lake" in "slake"): penalized
        return 0.4 + 0.2 * (shorter / longer) if longer > 0 else 0.0
    # Token overlap (handles "North Road" vs "N Road" etc.)
    q_tokens = set(query.split())
    c_tokens = set(candidate.split())
    if not q_tokens or not c_tokens:
        return 0.0
    overlap = len(q_tokens & c_tokens)
    total = max(len(q_tokens), len(c_tokens))
    return overlap / total if total > 0 else 0.0
