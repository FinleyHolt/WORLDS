"""Map a free-form object label to the graph category it files under.

The category (``osm_prior.CATEGORIES``) is the class a runtime node takes,
which Find filters and the 3D matcher gates on; a label naming an OSM
feature lands where ``category_of`` files it (a pool is ``leisure``), and an
unknown label is ``pois``. The mapping is ``prompts/class_hint_map.json``.
"""

from __future__ import annotations

import difflib
import functools
import json
from importlib import resources

from worlds.sws.osm_prior import CATEGORIES

_FALLBACK = "pois"
_CLOSE_MATCH_CUTOFF = 0.85


@functools.lru_cache(maxsize=1)
def _load_map() -> dict[str, str]:
    text = (
        resources.files("worlds.perception")
        .joinpath("prompts/class_hint_map.json")
        .read_text()
    )
    raw = json.loads(text)
    mapping = {k.lower(): v for k, v in raw.items() if not k.startswith("_")}
    stray = sorted(set(mapping.values()) - set(CATEGORIES))
    if stray:
        raise ValueError(f"class_hint_map.json maps labels to non-categories {stray}")
    return mapping


@functools.lru_cache(maxsize=2048)
def resolve_class_hint(free_form: str) -> str:
    """The graph category for ``free_form``: exact lower-case match, then a
    close match (cutoff 0.85), else ``"pois"``."""
    if not free_form:
        return _FALLBACK
    key = free_form.strip().lower()
    if not key:
        return _FALLBACK
    mapping = _load_map()
    direct = mapping.get(key)
    if direct is not None:
        return direct
    close = difflib.get_close_matches(
        key, mapping.keys(), n=1, cutoff=_CLOSE_MATCH_CUTOFF
    )
    if close:
        return mapping[close[0]]
    return _FALLBACK
