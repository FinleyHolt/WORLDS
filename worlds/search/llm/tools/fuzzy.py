"""Find's fallback when an unanchored text query keeps no row after every filter.

An instruction rarely spells a name the way the map does ("Holford Dr",
"univ hosp"). When a text query with no anchor matches nothing, Find tries
it again fuzzily: abbreviations expanded, plurals singularised, words within
an edit distance, and common OSM synonyms ("gas station" for ``fuel``),
scored in [0, 1] against each object's name and searchable text. Matches
scoring ``_FUZZY_THRESHOLD`` or more are kept, the best ``_FUZZY_MAX`` of
them, each row carrying its score. Prior features are reached through a
per-tile trigram index; runtime detections, which change every turn, by a
scan.
"""

from __future__ import annotations

import heapq
import re
from dataclasses import dataclass
from typing import Any

from worlds.search.llm.tools.context import ToolContext
from worlds.search.llm.tools.index import (
    _SEARCH_FEATURES_PASTE_WHITELIST,
    _extract_searchable_text,
    singularize,
)
from worlds.sws.graph.builder import NON_FEATURE_KEYS


_STREET_ABBREVS: dict[str, str] = {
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


_GENERAL_ABBREVS: dict[str, str] = {
    "hlth": "health",
    "ctr": "center",
    "cntr": "center",
    "cntrl": "central",
    "hosp": "hospital",
    "med": "medical",
    "comm": "community",
    "pharm": "pharmacy",
    "univ": "university",
    "elem": "elementary",
    "lib": "library",
    "govt": "government",
    "dept": "department",
    "stn": "station",
    "sta": "station",
    "apt": "apartment",
    "bldg": "building",
    "pk": "park",
    "mt": "mount",
    "mtn": "mountain",
    "intl": "international",
    "natl": "national",
    "urbn": "urban",
    "gdn": "garden",
    "gdns": "gardens",
    "mem": "memorial",
    "acad": "academy",
    "sch": "school",
}


_FUZZY_ABBREVS: dict[str, str] = {**_GENERAL_ABBREVS, **_STREET_ABBREVS}


_OSM_SYNONYMS: dict[str, list[str]] = {
    "bookstore": ["books", "bookshop"],
    "drugstore": ["pharmacy", "chemist"],
    "gas station": ["fuel"],
    "movie theater": ["cinema"],
    "movie theatre": ["cinema"],
    "grocery store": ["supermarket", "grocery"],
    "grocery": ["supermarket"],
    "residential area": ["residential"],
    "commercial area": ["commercial"],
    "industrial area": ["industrial"],
    "parking lot": ["parking", "surface"],
    "trail": ["footway", "path", "track", "cycleway"],
    "lake": ["water", "reservoir"],
    "river": ["waterway", "stream"],
    "creek": ["stream", "waterway"],
}


_FUZZY_THRESHOLD = 0.45
_FUZZY_MAX = 5


def _fuzzy_search_features(
    ctx: "ToolContext", query: str, categories: tuple[str, ...] | None = None
) -> list[dict[str, Any]]:
    """The best fuzzy matches for ``query`` (module docstring), of the
    classes in ``categories`` when given. Prior features are scored only
    when they share a trigram with the query or its OSM synonyms; a query
    with no trigram scans them all."""
    if not query or not query.strip():
        return []

    cache = _fuzzy_tile_cache(ctx.tile_name, ctx.features)

    q_lower = query.lower()
    syn_values = _OSM_SYNONYMS.get(q_lower)
    q_data = _fuzzy_prepare_query(query)
    q_norm = q_data[0]

    q_tris = set(_trigrams(q_norm))
    if syn_values:
        for sv in syn_values:
            q_tris |= _trigrams(sv.lower())

    if q_tris:
        candidate_idxs: set[int] = set()
        for tri in q_tris:
            idxs = cache.tri_to_idx.get(tri)
            if idxs:
                candidate_idxs.update(idxs)
        idx_iter: list[int] = list(candidate_idxs)
    else:
        idx_iter = list(range(len(cache.rows)))

    candidates: list[dict[str, Any]] = []
    for idx in idx_iter:
        fid, cat, name_prep, text_prep, cell_count, feat = cache.rows[idx]
        if categories is not None and cat not in categories:
            continue
        best = _fuzzy_best(q_data, syn_values, name_prep, text_prep)
        if best < _FUZZY_THRESHOLD:
            continue
        entry: dict[str, Any] = {"id": fid, "category": cat, "score": best}
        for k in _SEARCH_FEATURES_PASTE_WHITELIST:
            if k in feat and k not in entry:
                entry[k] = feat[k]
        if cell_count:
            entry["cell_count"] = cell_count
        candidates.append(entry)

    # Detections, which no tile cache holds, are scanned; their text is
    # their class.
    for fid, node in ctx.graph.nodes.copy().items():
        cls = node.class_name
        if node.provenance != "detected" or (categories is not None and cls not in categories):
            continue
        name = node.name or ""
        best = _fuzzy_best(q_data, syn_values, _fuzzy_prepare(name), _fuzzy_prepare(cls.lower()))
        if best < _FUZZY_THRESHOLD:
            continue
        entry = {"id": fid, "category": cls, "score": best}
        if name:
            entry["name"] = name
        if int(node.cell_count):
            entry["cell_count"] = int(node.cell_count)
        candidates.append(entry)

    return heapq.nlargest(
        _FUZZY_MAX,
        candidates,
        key=lambda c: (c["score"], 1 if c.get("name") else 0, c.get("cell_count", 0)),
    )


def _fuzzy_best(
    q_data: tuple,
    syn_values: list[str] | None,
    name_prep: tuple[str, set[str], str],
    text_prep: tuple[str, set[str], str],
) -> float:
    """A candidate's score: the better of its name's and its searchable
    text's (:func:`_fuzzy_score`), or 0.6 when the text carries one of the
    query's OSM synonyms, whichever is highest."""
    syn_score = 0.6 if syn_values and any(sv in text_prep[2] for sv in syn_values) else 0.0
    return max(_fuzzy_score(q_data, *name_prep), _fuzzy_score(q_data, *text_prep), syn_score)


@dataclass
class _FuzzyTileCache:
    """A tile's prior features prepared for scoring, and a trigram index
    over them, built on the tile's first fuzzy fallback and kept for the
    process. Each row is ``(fid, category, name, searchable text,
    cell_count, feature)``, name and text as :func:`_fuzzy_prepare` makes
    them."""

    rows: list[tuple[str, str, tuple[str, set[str], str], tuple[str, set[str], str], int, dict]]
    tri_to_idx: dict[str, list[int]]


_FUZZY_TILE_CACHE: dict[str, _FuzzyTileCache] = {}


def _fuzzy_tile_cache(tile_name: str, features: dict) -> _FuzzyTileCache:
    """The tile's cache, built on its first fuzzy fallback."""
    cached = _FUZZY_TILE_CACHE.get(tile_name)
    if cached is not None:
        return cached
    built = _build_fuzzy_tile_cache(features)
    _FUZZY_TILE_CACHE[tile_name] = built
    return built


def _build_fuzzy_tile_cache(features: dict) -> _FuzzyTileCache:
    rows: list = []
    tri_to_idx: dict[str, list[int]] = {}
    for cat, items in features.items():
        if cat in NON_FEATURE_KEYS or not isinstance(items, list):
            continue
        for i, feat in enumerate(items):
            if not isinstance(feat, dict):
                continue
            name_prep = _fuzzy_prepare(feat.get("name") or "")
            text_prep = _fuzzy_prepare(_extract_searchable_text(feat))
            idx = len(rows)
            rows.append((f"{cat}_{i}", cat, name_prep, text_prep,
                         len(feat["cells"]) if "cells" in feat else 0, feat))
            for tri in _trigrams(name_prep[0]):
                tri_to_idx.setdefault(tri, []).append(idx)
            for tri in _trigrams(text_prep[0]):
                bucket = tri_to_idx.setdefault(tri, [])
                if not bucket or bucket[-1] != idx:
                    bucket.append(idx)
    return _FuzzyTileCache(rows=rows, tri_to_idx=tri_to_idx)


def _trigrams(text: str) -> set[str]:
    """3-grams over a normalised string. Empty for inputs shorter than 3 chars."""
    if len(text) < 3:
        return set()
    return {text[i : i + 3] for i in range(len(text) - 2)}


def _fuzzy_prepare_query(query: str) -> tuple:
    """A query prepared once for every candidate: ``(q_norm, tokens with
    singulars, the tokens of 3+ characters for edit distance, (token, OSM
    synonyms) pairs)``."""
    q_norm = _fuzzy_normalize(query)
    qt = _fuzzy_expand_tokens(query)
    qt_long = {t for t in qt if len(t) >= 3}
    syn_targets: list[tuple[str, tuple[str, ...]]] = []
    for uq in qt:
        for sk, svs in _OSM_SYNONYMS.items():
            if uq in set(sk.lower().split()):
                syn_targets.append((uq, tuple(svs)))
                break
    return q_norm, qt, qt_long, syn_targets


def _fuzzy_score(
    q_data: tuple,
    cand_norm: str,
    cand_tokens: set[str],
    cand_lower: str,
) -> float:
    """How well a prepared query matches a prepared candidate, in [0, 1].

    The same normalised string scores 1.0; one containing the other 0.4 to
    1.0, 0.7 and up for a whole-word match; otherwise the share of query
    words matched exactly, within an edit distance or through an OSM
    synonym, weighted down by how close the edit-distance matches are.
    """
    q_norm, qt, qt_long, syn_targets = q_data
    if not q_norm or not cand_norm:
        return 0.0
    if q_norm == cand_norm:
        return 1.0
    if q_norm in cand_norm or cand_norm in q_norm:
        shorter, longer = (
            min(len(q_norm), len(cand_norm)),
            max(len(q_norm), len(cand_norm)),
        )
        short, long_ = (
            (q_norm, cand_norm)
            if len(q_norm) <= len(cand_norm)
            else (cand_norm, q_norm)
        )
        if re.search(r"\b" + re.escape(short) + r"\b", long_):
            return 0.7 + 0.3 * (shorter / longer) if longer else 0.0
        return 0.4 + 0.2 * (shorter / longer) if longer else 0.0
    if not qt or not cand_tokens:
        return 0.0
    overlap = len(qt & cand_tokens)
    unmatched_long = qt_long - cand_tokens
    edit_matches, edit_sum = 0, 0.0
    if unmatched_long:
        ct_long = [uc for uc in cand_tokens if len(uc) >= 3]
        if ct_long:
            for uq in unmatched_long:
                best = max(
                    1.0 - _edit_distance(uq, uc) / max(len(uq), len(uc))
                    for uc in ct_long
                )
                if best >= 0.7:
                    edit_matches += 1
                    edit_sum += best
    syn_matches = 0
    if syn_targets:
        unmatched_all = qt - cand_tokens
        for uq, svs in syn_targets:
            if uq in unmatched_all and any(sv in cand_lower for sv in svs):
                syn_matches += 1
    total = overlap + edit_matches + syn_matches
    if total == 0:
        return 0.0
    ratio = total / len(qt)
    quality = (edit_sum / edit_matches) if edit_matches else 1.0
    return ratio * (0.4 + 0.6 * quality)


def _fuzzy_prepare(text: str) -> tuple[str, set[str], str]:
    """A candidate string as :func:`_fuzzy_score` reads it: normalised, its
    token set with the singular forms added, and lower-cased as written."""
    return _fuzzy_normalize(text), _fuzzy_expand_tokens(text), text.lower()


def _fuzzy_normalize(text: str) -> str:
    """Lowercase, strip punctuation, expand abbreviations."""
    text = text.lower()
    text = re.sub(r"[_\-/]", " ", text)
    text = re.sub(r"[^\w\s]", "", text)
    return " ".join(_FUZZY_ABBREVS.get(t, t) for t in text.split())


def _fuzzy_expand_tokens(text: str) -> set[str]:
    """Token set after normalization + singularization."""
    tokens = set(_fuzzy_normalize(text).split())
    return tokens | {singularize(t) for t in tokens}


def _edit_distance(a: str, b: str) -> int:
    """Levenshtein edit distance."""
    if len(a) < len(b):
        return _edit_distance(b, a)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a):
        curr = [i + 1]
        for j, cb in enumerate(b):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[j] + 1, prev[j + 1] + 1, prev[j] + cost))
        prev = curr
    return prev[-1]
