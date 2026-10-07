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
    """Simple English plural suffix stripping: the one rule Find's category
    matching and the fuzzy fallback's token matching share."""
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("ches", "shes", "ses", "xes")):
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss") and len(word) > 2:
        return word[:-1]
    return word


def _build_feature_index(features: dict) -> dict[str, dict]:
    """Build a stable ID -> feature dict from the features mapping.

    Iterates the per-class lists the caller supplied; no closed
    vocabulary. Non-list entries (``bbox``, ``georef``, ``_tile_name``,
    ``nlcd_zones``) are skipped.

    Keying mirrors the graph builder's id scheme, ``{category}_{i}``, so
    ``ctx._feature_index.get(graph_node_id)`` always resolves. Every
    prior feature is tagged ``source_tier="osm_prebake"`` so
    search_features results expose source provenance to the LLM.
    """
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
    """Add runtime-detected graph nodes into the feature index in-place.

    A detected node lives only in ``graph.nodes``; it never enters the OSM
    features dict. Without this, Find's text filter and ranking cannot
    reach them, nor can the readers of ``ctx._feature_index`` in
    ``worlds/search/reasoning/`` (a binding's evidence kind, the name
    lookup). Each detected node gets a feature-shaped row: its name, tags
    and source tier, and its ``semantic_attributes`` flattened onto the
    row, each attribute's values most observed first.
    """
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


# Text search reads names and tag values only. A row's provenance
# (``source``, ``source_tier``, ``osm_id``) is kept out, at the top level and
# in a detection's ``tags``, so no query word matches a row's provenance. A
# detection's colour read (``color``, ``color_conf``) is kept out too: a
# queried colour ranks by it (``_color_rank``), and a digit in a query never
# matches a confidence.
# ``descriptions`` is hard-walled out too: CityRefer ships ~4-6 NL
# descriptions per object; the per-episode operator instruction is one item
# of that list, so a ranker that matched on them would return the target at
# rank 0. The bake (benchmarks/citynav/bake_osm_tiles.py) writes OSM rows,
# which carry no ``descriptions`` at all; this entry keeps a regression there
# out of search ranking. A row's geometry (``cells``,
# ``centroid_row``/``centroid_col``) is numeric, which the blob never reads.
_SEARCHABLE_TEXT_DENYLIST: frozenset[str] = frozenset(
    {"descriptions", "source", "source_tier", "osm_id", "color", "color_conf"}
)


def _extract_searchable_text(feat: dict) -> str:
    """Concatenate string-valued fields into a searchable blob.

    Walks top-level strings, lists of strings, and dict-of-strings (so
    nested ``tags={"object_type": "Building"}`` becomes searchable). Also
    recurses one level into list-of-dicts. Keys in
    ``_SEARCHABLE_TEXT_DENYLIST`` are skipped at the top level and in a
    nested dict; see the denylist comment for why each is there.
    """
    parts: list[str] = []
    for key, val in feat.items():
        if key in _SEARCHABLE_TEXT_DENYLIST:
            continue
        if isinstance(val, str):
            parts.append(val.lower())
        elif isinstance(val, list):
            for item in val:
                if isinstance(item, str):
                    parts.append(item.lower())
                elif isinstance(item, dict):
                    for v in item.values():
                        if isinstance(v, str):
                            parts.append(v.lower())
        elif isinstance(val, dict):
            for k, v in val.items():
                if isinstance(v, str) and k not in _SEARCHABLE_TEXT_DENYLIST:
                    parts.append(v.lower())
    return " ".join(parts)


def _matches(query: str, text: str) -> bool:
    """Check if all query tokens appear in the searchable text."""
    tokens = query.lower().split()
    return all(tok in text for tok in tokens)


def unmatched_query_tokens(query: str, texts: "Iterable[str]") -> list[str]:
    """Query tokens that appear in NO searchable text.

    A search that returns nothing says which of its words the world has
    never heard of, so the caller drops those instead of the whole
    query: "reddish brown lot" fails on "reddish" while "lot" is in every
    parking row's tags.
    """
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
    """``(query without its colour words, the colour words it carried)``.

    Colour is ORDERING-only: the first half is what the text filter sees,
    the second is what the ranker orders by. A query that is only colour
    words yields an empty filter, so every candidate passes.
    """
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


# Per-tile IDF over the tile's prior features, cached by ``tile_name`` for
# the worker's life. Used by _score_candidate to weight matches on rare
# query tokens more heavily than common ones. The prior is the same for
# every episode on a tile, so the weights are too: an episode's runtime
# detections never reach a later episode's ranking.
_TILE_IDF_CACHE: dict[str, dict[str, float]] = {}


def _tile_idf(ctx: "ToolContext") -> dict[str, float]:
    """Return {token -> idf} over every prior feature's searchable text.

    idf(t) = log((N + 1) / (df(t) + 1)) + 1. A token that appears in one
    feature on a tile of N=500 gets idf ~ log(501/2)+1 ≈ 6.5; a generic
    token that appears in 300 of them gets idf ~ log(501/301)+1 ≈ 1.5. A
    token no prior feature carries weighs 1.0 at the lookup.
    """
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


# Relative weights. Exact-name match dominates; then phrase/prefix; then
# IDF-weighted token coverage in the name; then token coverage across the
# rest of the searchable text (tags, description, aliases). cell_count
# contributes only a small log-scaled tiebreaker so large unnamed features
# never drown a small named one.
_W_EXACT = 10.0
_W_PHRASE = 5.0
_W_PREFIX = 3.0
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
    elif q_norm and name.startswith(q_norm):
        score += _W_PREFIX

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
