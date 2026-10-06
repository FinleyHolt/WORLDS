"""Find's fallback when no object carries every word of the query.

An instruction rarely spells a name the way the map does ("Holford Dr",
"univ hosp"). When a text query with no anchor matches nothing, Find tries
it again fuzzily: abbreviations expanded, plurals singularised, words within
an edit distance, and common OSM synonyms ("gas station" for ``fuel``),
scored in [0, 1] against each object's name and searchable text. Matches
scoring ``_FUZZY_THRESHOLD`` or more are kept, the best ``_FUZZY_MAX`` of
them. Prior features are reached through a per-tile trigram index; runtime
detections, which change every turn, by a scan.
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
    ctx: "ToolContext", query: str, category: str | None = None
) -> list[dict[str, Any]]:
    """Fuzzy search tile features by name/tags. Returns scored matches.

    Uses a per-tile cache (``_FuzzyTileCache``) of pre-normalised feature
    strings + a trigram inverted index. The trigram index restricts the
    scoring loop to features sharing at least one 3-gram with the query
    (or any of the query's OSM synonym values), turning an O(N) scan
    into O(small candidate set) for typical queries. Queries shorter
    than 3 chars after normalisation fall back to the full scan.
    """
    if not query or not query.strip():
        return []

    cache = _get_fuzzy_tile_cache(ctx.tile_name, ctx.features)

    q_lower = query.lower()
    syn_values = _OSM_SYNONYMS.get(q_lower)
    q_data = _fuzzy_prepare_query(query)
    q_norm = q_data[0]

    if cache is None:
        return _fuzzy_search_features_uncached(ctx, query, category, q_data, syn_values)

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
        idx_iter = list(range(len(cache.fids)))

    cat_filter = category if category else None

    candidates: list[dict[str, Any]] = []
    for idx in idx_iter:
        if cat_filter is not None and cache.cats[idx] != cat_filter:
            continue
        n_norm = cache.name_norm[idx]
        name_score = (
            _fuzzy_score_cached(
                q_data, n_norm, cache.name_tokens[idx], cache.name_lower[idx]
            )
            if n_norm
            else 0.0
        )
        text_score = _fuzzy_score_cached(
            q_data,
            cache.text_norm[idx],
            cache.text_tokens[idx],
            cache.text_lower[idx],
        )
        syn_score = (
            0.6
            if syn_values and any(sv in cache.text_lower[idx] for sv in syn_values)
            else 0.0
        )
        best = max(name_score, text_score, syn_score)
        if best < _FUZZY_THRESHOLD:
            continue
        feat = cache.feats[idx]
        entry: dict[str, Any] = {
            "id": cache.fids[idx],
            "category": cache.cats[idx],
            "score": best,
        }
        for k in _SEARCH_FEATURES_PASTE_WHITELIST:
            if k in feat and k not in entry:
                entry[k] = feat[k]
        if cache.cell_counts[idx]:
            entry["cell_count"] = cache.cell_counts[idx]
        candidates.append(entry)

    _score_detected_into(ctx, q_data, syn_values, cat_filter, candidates)

    return heapq.nlargest(
        _FUZZY_MAX,
        candidates,
        key=lambda c: (c["score"], 1 if c.get("name") else 0, c.get("cell_count", 0)),
    )


def _score_detected_into(
    ctx: "ToolContext",
    q_data: tuple,
    syn_values: tuple | None,
    cat_filter: str | None,
    candidates: list[dict[str, Any]],
) -> None:
    """Linear-scan SAM-detected runtime nodes and append fuzzy matches.

    Detected nodes carry no static prebake feature dict, so the
    trigram-cached path can't reach them. Counts are small (low hundreds
    in typical episodes), so a full scan with ``_fuzzy_match_score_pre``
    per node is cheap enough to run on every fuzzy fallback. No caching:
    the detected set mutates each turn as ingest folds in new SAM
    observations.
    """
    rg = ctx.graph
    if rg is None or not rg.nodes:
        return
    for fid, node in rg.nodes.copy().items():
        if getattr(node, "provenance", "prebaked") != "detected":
            continue
        cls = getattr(node, "class_name", None) or ""
        if cat_filter is not None and cls != cat_filter:
            continue
        name = getattr(node, "name", None) or ""
        # Build a searchable string from semantic_attributes so the fuzzy
        # ranker can match colour/shape/material descriptors the LLM emits.
        sem = getattr(node, "semantic_attributes", None) or {}
        sem_parts: list[str] = []
        for vals in sem.values():
            if isinstance(vals, dict):
                sem_parts.extend(str(v).lower() for v in vals.keys())
            elif isinstance(vals, (list, tuple)):
                sem_parts.extend(str(v).lower() for v in vals)
        searchable = " ".join([cls.lower(), *sem_parts]).strip()
        name_score = _fuzzy_match_score_pre(q_data, name) if name else 0.0
        text_score = _fuzzy_match_score_pre(q_data, searchable) if searchable else 0.0
        syn_score = (
            0.6 if syn_values and any(sv in searchable for sv in syn_values) else 0.0
        )
        best = max(name_score, text_score, syn_score)
        if best < _FUZZY_THRESHOLD:
            continue
        entry: dict[str, Any] = {
            "id": fid,
            "category": cls,
            "score": best,
        }
        if name:
            entry["name"] = name
        cc = int(getattr(node, "cell_count", 0) or 0)
        if cc:
            entry["cell_count"] = cc
        candidates.append(entry)


def _fuzzy_search_features_uncached(
    ctx: "ToolContext",
    query: str,
    category: str | None,
    q_data: tuple,
    syn_values: tuple | None,
) -> list[dict[str, Any]]:
    """Fallback path when no ``tile_name`` is available to key the cache."""
    if category:
        categories: tuple[str, ...] = (category,)
    else:
        categories = tuple(
            k
            for k, v in ctx.features.items()
            if k not in NON_FEATURE_KEYS and isinstance(v, list)
        )
    candidates: list[dict[str, Any]] = []
    for cat in categories:
        for i, feat in enumerate(ctx.features.get(cat, [])):
            if not isinstance(feat, dict):
                continue
            name = feat.get("name") or ""
            name_score = _fuzzy_match_score_pre(q_data, name) if name else 0.0
            searchable = _extract_searchable_text(feat)
            text_score = _fuzzy_match_score_pre(q_data, searchable)
            syn_score = (
                0.6
                if syn_values and any(sv in searchable for sv in syn_values)
                else 0.0
            )
            best = max(name_score, text_score, syn_score)
            if best < _FUZZY_THRESHOLD:
                continue
            entry: dict[str, Any] = {"id": f"{cat}_{i}", "category": cat, "score": best}
            for k in _SEARCH_FEATURES_PASTE_WHITELIST:
                if k in feat and k not in entry:
                    entry[k] = feat[k]
            if "cells" in feat:
                entry["cell_count"] = len(feat["cells"])
            candidates.append(entry)
    return heapq.nlargest(
        _FUZZY_MAX,
        candidates,
        key=lambda c: (c["score"], 1 if c.get("name") else 0, c.get("cell_count", 0)),
    )


@dataclass
class _FuzzyTileCache:
    """Per-tile cache of normalised feature data + trigram inverted index.

    Built lazily on the first fuzzy fallback for a given ``tile_name`` and
    reused across turns and episodes. Memory cost is ~9k features ×
    (4 short strings + 2 token sets + ~40 trigrams) per tile; negligible.

    The trigram index lets us prune the candidate set from O(N_features)
    to features that share at least one 3-gram with the (possibly
    synonym-expanded) query, before the per-candidate scoring loop runs.
    """

    fids: list[str]
    cats: list[str]
    name_norm: list[str]
    name_tokens: list[set[str]]
    name_lower: list[str]
    text_norm: list[str]
    text_tokens: list[set[str]]
    text_lower: list[str]
    cell_counts: list[int]
    has_name: list[bool]
    feats: list[dict]
    tri_to_idx: dict[str, list[int]]


_FUZZY_TILE_CACHE: dict[str, _FuzzyTileCache] = {}


def _get_fuzzy_tile_cache(
    tile_name: str | None, features: dict
) -> _FuzzyTileCache | None:
    if not tile_name or not features:
        return None
    cached = _FUZZY_TILE_CACHE.get(tile_name)
    if cached is not None:
        return cached
    built = _build_fuzzy_tile_cache(tile_name, features)
    _FUZZY_TILE_CACHE[tile_name] = built
    return built


def _build_fuzzy_tile_cache(tile_name: str, features: dict) -> _FuzzyTileCache:
    fids: list[str] = []
    cats: list[str] = []
    name_norm: list[str] = []
    name_tokens: list[set[str]] = []
    name_lower: list[str] = []
    text_norm: list[str] = []
    text_tokens: list[set[str]] = []
    text_lower: list[str] = []
    cell_counts: list[int] = []
    has_name: list[bool] = []
    feats: list[dict] = []
    tri_to_idx: dict[str, list[int]] = {}

    for cat, items in features.items():
        if cat in NON_FEATURE_KEYS or not isinstance(items, list):
            continue
        for i, feat in enumerate(items):
            if not isinstance(feat, dict):
                continue
            name = feat.get("name") or ""
            searchable = _extract_searchable_text(feat)
            n_norm = _fuzzy_normalize(name) if name else ""
            t_norm = _fuzzy_normalize(searchable) if searchable else ""
            n_toks = _fuzzy_expand_tokens(name) if name else set()
            t_toks = _fuzzy_expand_tokens(searchable) if searchable else set()

            idx = len(fids)
            fids.append(f"{cat}_{i}")
            cats.append(cat)
            name_norm.append(n_norm)
            name_tokens.append(n_toks)
            name_lower.append(name.lower())
            text_norm.append(t_norm)
            text_tokens.append(t_toks)
            text_lower.append(
                searchable
            )  # already lowercase from _extract_searchable_text
            cell_counts.append(len(feat["cells"]) if "cells" in feat else 0)
            has_name.append(bool(name))
            feats.append(feat)

            for tri in _trigrams(n_norm):
                tri_to_idx.setdefault(tri, []).append(idx)
            for tri in _trigrams(t_norm):
                bucket = tri_to_idx.setdefault(tri, [])
                if not bucket or bucket[-1] != idx:
                    bucket.append(idx)
    return _FuzzyTileCache(
        fids=fids,
        cats=cats,
        name_norm=name_norm,
        name_tokens=name_tokens,
        name_lower=name_lower,
        text_norm=text_norm,
        text_tokens=text_tokens,
        text_lower=text_lower,
        cell_counts=cell_counts,
        has_name=has_name,
        feats=feats,
        tri_to_idx=tri_to_idx,
    )


def _trigrams(text: str) -> set[str]:
    """3-grams over a normalised string. Empty for inputs shorter than 3 chars."""
    if len(text) < 3:
        return set()
    return {text[i : i + 3] for i in range(len(text) - 2)}


def _fuzzy_prepare_query(query: str) -> tuple:
    """Pre-normalise a query once for re-use across many candidate scorings.

    Returns ``(q_norm, qt, qt_long, syn_targets)``:
      - ``q_norm``: normalised query string
      - ``qt``: expanded token set (with singularised variants)
      - ``qt_long``: tokens with len>=3 used for the edit-distance phase
      - ``syn_targets``: pre-resolved OSM synonym values to test on the
        candidate raw lowercase string, paired with the originating ``uq``
    """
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


def _fuzzy_score_cached(
    q_data: tuple,
    cand_norm: str,
    cand_tokens: set[str],
    cand_lower: str,
) -> float:
    """Score a single candidate using fully pre-normalised query + candidate.

    Mirrors ``_fuzzy_match_score_pre`` exactly but skips the candidate-side
    ``_fuzzy_normalize`` and token-set construction since both come from
    the per-tile cache.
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


def _fuzzy_match_score_pre(q_data: tuple, candidate: str) -> float:
    """Score helper that takes pre-normalised query data.

    Scores how well a query matches a candidate string in ``[0, 1]`` but
    skips the repeat work of re-normalising the query each call. Hot path inside
    ``_fuzzy_search_features`` where we call this twice per feature
    against ~10k features.
    """
    q_norm, qt, qt_long, syn_targets = q_data
    c = _fuzzy_normalize(candidate)
    if not q_norm or not c:
        return 0.0
    if q_norm == c:
        return 1.0
    if q_norm in c or c in q_norm:
        shorter, longer = min(len(q_norm), len(c)), max(len(q_norm), len(c))
        short, long_ = (q_norm, c) if len(q_norm) <= len(c) else (c, q_norm)
        if re.search(r"\b" + re.escape(short) + r"\b", long_):
            return 0.7 + 0.3 * (shorter / longer) if longer else 0.0
        return 0.4 + 0.2 * (shorter / longer) if longer else 0.0
    if not qt:
        return 0.0
    ct = set(c.split())
    ct |= {_singularize(t) for t in ct}
    if not ct:
        return 0.0
    overlap = len(qt & ct)
    unmatched_long = qt_long - ct
    edit_matches, edit_sum = 0, 0.0
    if unmatched_long:
        ct_long = [uc for uc in ct if len(uc) >= 3]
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
        c_lower = candidate.lower()
        unmatched_all = qt - ct
        for uq, svs in syn_targets:
            if uq in unmatched_all and any(sv in c_lower for sv in svs):
                syn_matches += 1
    total = overlap + edit_matches + syn_matches
    if total == 0:
        return 0.0
    ratio = total / len(qt)
    quality = (edit_sum / edit_matches) if edit_matches else 1.0
    return ratio * (0.4 + 0.6 * quality)


def _fuzzy_normalize(text: str) -> str:
    """Lowercase, strip punctuation, expand abbreviations."""
    text = text.lower()
    text = re.sub(r"[_\-/]", " ", text)
    text = re.sub(r"[^\w\s]", "", text)
    return " ".join(_FUZZY_ABBREVS.get(t, t) for t in text.split())


def _singularize(word: str) -> str:
    """Simple English plural suffix stripping."""
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("ches", "shes", "ses", "xes")):
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss") and len(word) > 2:
        return word[:-1]
    return word


def _fuzzy_expand_tokens(text: str) -> set[str]:
    """Token set after normalization + singularization."""
    tokens = set(_fuzzy_normalize(text).split())
    return tokens | {_singularize(t) for t in tokens} - tokens | tokens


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
