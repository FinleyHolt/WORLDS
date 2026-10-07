"""The text index Find matches a description against.

Find returns the objects whose names and tags match a description (paper
§III-B). Every object in the graph has one row in the index, keyed by its
graph id: a prior feature as the bake wrote it, and a runtime detection as a
feature-shaped row carrying its perceived attributes. A query matches a row
when every word but its colour words appears in the row's searchable text;
colour words only order the matches. Matches rank by an IDF-weighted
coverage of the query over the name and then the rest of the row, with the
weights taken from the tile's prior alone, so one episode's detections never
move the next one's ranking.
"""

from __future__ import annotations

import math
import re
from typing import Any, Iterable, TYPE_CHECKING

from worlds.perception.viz.color import W2C_NAMES
from worlds.sws.graph.builder import NON_FEATURE_KEYS
from worlds.sws.graph.model import ObjectGraph

if TYPE_CHECKING:
    from worlds.search.llm.tools.context import ToolContext


def singularize(word: str) -> str:
    """Strip an English plural suffix; Find's category match and the fuzzy
    fallback share this one rule."""
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("ches", "shes", "ses", "xes")):
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss") and len(word) > 2:
        return word[:-1]
    return word


def _build_feature_index(features: dict) -> dict[str, dict]:
    """The prior's rows by graph id (``{category}_{i}``, the builder's
    scheme), each tagged ``source_tier="osm_prebake"``; non-list entries
    are skipped."""
    index: dict[str, dict] = {}
    if not features:
        return index
    for category, items in features.items():
        if category in NON_FEATURE_KEYS:
            continue
        if not isinstance(items, list):
            continue
        for i, feat in enumerate(items):
            if not isinstance(feat, dict):
                continue
            fid = f"{category}_{i}"
            feat.setdefault("source_tier", "osm_prebake")
            index[fid] = {"category": category, "feature": feat}
    return index


def _augment_index_with_detected(index: dict[str, dict], graph: ObjectGraph) -> None:
    """Add each detected node to ``index`` as a feature-shaped row: its
    name, tags and source tier, and each ``semantic_attributes`` key's
    values, most observed first. Find's text filter and the readers of
    ``ctx._feature_index`` reach detections through it."""
    # A snapshot, one C-level copy: the walk never sees the dict change size.
    for fid, node in graph.nodes.copy().items():
        if node.provenance != "detected":
            continue
        if fid in index:
            continue
        tags = dict(node.tags)
        feat: dict[str, Any] = {
            "name": node.name,
            "tags": tags,
            "source_tier": tags["source_tier"],
        }
        for key, counts in node.semantic_attributes.items():
            ranked = sorted(counts.items(), key=lambda kv: -kv[1])
            feat[key] = [v for v, _ in ranked]
        index[fid] = {"category": node.class_name, "feature": feat}


# Keys text search never reads: provenance (``source``, ``osm_id``, and every
# ``source_*`` key) and the colour read, which only ranks (``_color_rank``).
_SEARCHABLE_TEXT_DENYLIST: frozenset[str] = frozenset(
    {"source", "osm_id", "color", "color_conf"}
)


def _searchable_key(key: str) -> bool:
    return key not in _SEARCHABLE_TEXT_DENYLIST and not key.startswith("source_")


def _extract_searchable_text(feat: dict) -> str:
    """Every string field of a row, lower-cased and joined: top-level
    strings, lists of strings and a dict's string values (``tags``),
    skipping the denylisted keys at both levels."""
    parts: list[str] = []
    for key, val in feat.items():
        if not _searchable_key(key):
            continue
        if isinstance(val, str):
            parts.append(val.lower())
        elif isinstance(val, list):
            parts.extend(item.lower() for item in val if isinstance(item, str))
        elif isinstance(val, dict):
            for k, v in val.items():
                if isinstance(v, str) and _searchable_key(k):
                    parts.append(v.lower())
    return " ".join(parts)


def _matches(query: str, text: str) -> bool:
    """Whether every query token appears in ``text``."""
    tokens = query.lower().split()
    return all(tok in text for tok in tokens)


def unmatched_query_tokens(query: str, texts: "Iterable[str]") -> list[str]:
    """The query tokens no text carries, so an empty search can say which
    words to drop."""
    tokens = [t for t in query.lower().split() if t]
    if not tokens:
        return []
    seen = set()
    for text in texts:
        for tok in tokens:
            if tok not in seen and tok in text:
                seen.add(tok)
        if len(seen) == len(tokens):
            break
    return [t for t in tokens if t not in seen]


# Colour words a query may carry. The perceived vocabulary is
# ``worlds.perception.viz.color.W2C_NAMES``; the rest are cue words an
# operator instruction uses for the same families ("grey", "silver", ...).
_COLOR_WORDS: frozenset[str] = frozenset(W2C_NAMES) | frozenset(
    {"grey", "silver", "maroon", "tan", "beige", "gold", "dark", "light"}
)


def _split_color_words(query: str) -> tuple[str, frozenset[str]]:
    """``(query without its colour words, the colour words it carried)``:
    the text filter's words and the ranker's. A query of colour words alone
    filters nothing."""
    words = query.lower().split()
    colors = frozenset(w for w in words if w in _COLOR_WORDS)
    return " ".join(w for w in words if w not in _COLOR_WORDS), colors


def _color_rank(colors: frozenset[str], feat: dict | None) -> float:
    """``color_conf`` when the row's perceived colour carries a queried
    word, else 0.0. The perceived colour is a mixture string
    (``"white 0.62 / gray 0.31"``, ``viz/color.py``) so a substring test
    over its words is the match; ``grey`` reads as ``gray``.
    """
    if not colors or not feat:
        return 0.0
    raw = feat.get("color")
    parts = raw if isinstance(raw, list) else [raw]
    seen = {w for part in parts if isinstance(part, str) for w in part.lower().split()}
    if "gray" in seen:
        seen.add("grey")
    if not (colors & seen):
        return 0.0
    conf = feat.get("color_conf")
    if isinstance(conf, list):
        conf = conf[0] if conf else None
    try:
        return max(float(conf), 1e-6) if conf is not None else 1e-6
    except (TypeError, ValueError):
        return 1e-6


_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


# Per-tile IDF over the prior alone, cached for the process, so one
# episode's detections never move another's ranking.
_TILE_IDF_CACHE: dict[str, dict[str, float]] = {}


def _tile_idf(ctx: "ToolContext") -> dict[str, float]:
    """``{token: idf}`` over the tile's prior features' searchable text,
    ``idf(t) = log((N + 1) / (df(t) + 1)) + 1``; a token no prior feature
    carries weighs 1.0 at the lookup."""
    cached = _TILE_IDF_CACHE.get(ctx.tile_name)
    if cached is not None:
        return cached
    df: dict[str, int] = {}
    n_docs = 0
    for category, items in ctx.features.items():
        if category in NON_FEATURE_KEYS or not isinstance(items, list):
            continue
        for feat in items:
            if not isinstance(feat, dict):
                continue
            n_docs += 1
            for tok in set(_tokenize(_extract_searchable_text(feat))):
                df[tok] = df.get(tok, 0) + 1
    idf = {tok: math.log((n_docs + 1) / (v + 1)) + 1.0 for tok, v in df.items()}
    _TILE_IDF_CACHE[ctx.tile_name] = idf
    return idf


# Relevance weights: exact name, then phrase in the name, then IDF-weighted
# token coverage of the name and of the rest of the row; a log cell count
# only breaks ties.
_W_EXACT = 10.0
_W_PHRASE = 5.0
_W_NAME_TOK = 4.0
_W_TEXT_TOK = 1.5
_W_CELL = 0.05


def _score_candidate(
    q_tokens: list[str],
    q_norm: str,
    cand: dict,
    feat: dict | None,
    idf: dict[str, float],
) -> float:
    if not q_tokens:
        return 0.0

    name = str(cand.get("name") or "").lower()
    name_tokens = set(_tokenize(name))

    if feat is not None:
        full_text = _extract_searchable_text(feat)
    else:
        full_text = name
    full_tokens = set(_tokenize(full_text))
    rest_tokens = full_tokens - name_tokens

    q_idf_sum = sum(idf.get(tok, 1.0) for tok in q_tokens) or 1.0

    score = 0.0
    if name and name == q_norm:
        score += _W_EXACT
    elif q_norm and q_norm in name:
        score += _W_PHRASE

    matched_name_idf = sum(idf.get(tok, 1.0) for tok in q_tokens if tok in name_tokens)
    score += _W_NAME_TOK * (matched_name_idf / q_idf_sum)

    matched_rest_idf = sum(idf.get(tok, 1.0) for tok in q_tokens if tok in rest_tokens)
    score += _W_TEXT_TOK * (matched_rest_idf / q_idf_sum)

    cc = int(cand.get("cell_count") or 0)
    score += _W_CELL * math.log1p(cc)

    return score


_SEARCH_FEATURES_PASTE_WHITELIST: tuple[str, ...] = (
    "name",
    "source_tier",
)
