"""Map a free-form object label to the graph category it files under.

The segmenter's detections carry a ``class_hint``: the class the runtime
node takes, which ``search_features`` filters by ``category=`` beside the
prior's nodes and the 3D track matcher gates on. Its vocabulary is the
prior's, ``worlds.sws.osm_prior.CATEGORIES``, and a label naming an OSM
feature lands where ``category_of`` files that feature (a pool is
``leisure``, as ``leisure=swimming_pool`` is). An unknown label is a
``pois``, kept.

The mapping lives in ``prompts/class_hint_map.json`` (package data); a value
that is not a category is refused at load. The resolver normalises the
query (lowercase, strip), tries an exact hit first, then
``difflib.get_close_matches`` with a tight cutoff so a "buildings" vs
"building" variant lands in the same category.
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
    """Return the graph category for ``free_form``.

    Lookup order: exact lower-case match, then close-match against the
    mapping keys (cutoff 0.85). Returns ``"pois"`` when nothing matches.
    """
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
