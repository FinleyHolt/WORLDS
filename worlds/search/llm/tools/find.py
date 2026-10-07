"""Find (``search_features``): the objects matching a description.

Paper §III-B: Find returns the identifiers of objects matching a
description, filtered by name, tag, class, provenance (prior or runtime),
size, and spatial relation to one or more anchors. Every filter is optional
and they compose by AND. A call takes its candidates (every object, or the
ones related to the anchors: ``anchors``), keeps those that pass the class,
text, orientation and size filters, and ranks them (``index``); a text
query with no anchor that keeps nothing is tried again fuzzily (``fuzzy``).
An anchor id the graph does not hold is answered with an error naming it.
Every row carries its ``provenance_state``: ``prior``, ``prior_confirmed``
(a prior the drone has looked at) or ``runtime``. A text search that finds
nothing answers with one note row: the words no object carries, that no one
object carries them all, or that the other filters emptied the result.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from worlds.search.llm.tools.anchors import _anchored_candidates, _normalize_anchor_ids
from worlds.search.llm.tools.context import ToolContext
from worlds.search.llm.tools.fuzzy import _fuzzy_search_features
from worlds.search.llm.tools.index import (
    _SEARCH_FEATURES_PASTE_WHITELIST,
    _color_rank,
    _extract_searchable_text,
    _matches,
    _score_candidate,
    _split_color_words,
    _tile_idf,
    _tokenize,
    singularize,
    unmatched_query_tokens,
)
from worlds.sws.graph.provenance import (
    PRIOR_CONFIRMED,
    RUNTIME,
    classify_node,
    iter_unified_nodes,
)


_MAX_RESULTS = 20


def search_features(
    ctx: ToolContext,
    query: str | None = None,
    category: str | None = None,
    orientation_min: float | None = None,
    orientation_max: float | None = None,
    min_orientation_confidence: float | None = None,
    min_cell_count: int | None = None,
    max_cell_count: int | None = None,
    anchor_feature_id: str | list[str] | None = None,
    relation: str | None = None,
    direction: str | None = None,
    radius_m: float | None = None,
    provenance_filter: str | None = None,
) -> list[dict[str, Any]]:
    """Composable feature search; all filters optional, AND composition.

    Results span the one world-state surface (map prior + in-flight
    detections); every row carries ``provenance_state``
    (``prior`` / ``prior_confirmed`` / ``runtime``).
    ``provenance_filter`` restricts to one of those states.

    ``anchor_feature_id`` accepts a single id or a list of ids. With a list,
    the spatial filter ANDs across every anchor: candidates must satisfy
    ``relation`` / ``direction`` / ``radius_m`` against EVERY anchor.

    Colour is ORDERING-only, never a filter. A colour word in ``query``
    (``_COLOR_WORDS``) is lifted out of the text filter, so no row is
    dropped for its colour; rows whose perceived colour carries the word
    sort first, by ``color_conf`` (``worlds/perception/viz/color.py``),
    and the rest follow in relevance order. A hard colour cut was measured
    dropping the ground truth: the pixel colour of the target car
    disagrees with the cue word on a large share of episodes, so a filter
    on it removes the answer from the candidate set.
    """
    if all(
        v is None
        for v in (
            query, category, orientation_min, orientation_max, min_orientation_confidence,
            min_cell_count, max_cell_count, anchor_feature_id, relation, direction, radius_m,
            provenance_filter,
        )
    ):
        return [{"error": "Provide at least one filter parameter."}]

    anchors, unknown = _normalize_anchor_ids(ctx, anchor_feature_id)
    if unknown:
        return [{"error": (
            f"unknown anchor id(s): {', '.join(unknown)}; anchor_feature_id takes an id "
            "a search_features or get_feature_context result returned"
        )}]
    text_query, q_colors = _split_color_words(query) if query else ("", frozenset())
    shape = _ShapeFilter(
        orientation_min, orientation_max, min_orientation_confidence, min_cell_count, max_cell_count
    )

    candidates = _candidates(ctx, anchors, relation, radius_m, direction, category, provenance_filter)
    # Category filter, open-vocab: the user's requested label may differ
    # from the tile's actual class name (plural/singular/case/partial), so a
    # row matches the resolved tuple, not the raw label. Colour words are
    # out of the text filter: they order, never drop.
    resolved_categories = _resolve_category_label(ctx, category) if category else None
    # Every filter, then the ranking, then the cut.
    results = _tag_provenance(ctx, [
        cand
        for cand in candidates
        if (not category or cand.get("category") in resolved_categories)
        and (not text_query or _carries_every_word(ctx, cand["id"], text_query))
        and shape.admits(ctx, cand)
    ], provenance_filter)
    if query:
        _rank_by_relevance(ctx, results, query, q_colors)
    results = results[:_MAX_RESULTS]

    # A text query with no anchor that kept nothing is tried fuzzily, under
    # the same orientation, size and provenance filters.
    if not results and query and not anchors:
        fuzzy = _fuzzy_search_features(ctx, query, resolved_categories)
        results = _tag_provenance(
            ctx, [cand for cand in fuzzy if shape.admits(ctx, cand)], provenance_filter
        )[:_MAX_RESULTS]

    if not results and text_query:
        return [_no_feature_carries(ctx, query, text_query)]
    return results


def _candidates(
    ctx: ToolContext,
    anchors: tuple[str, ...],
    relation: str | None,
    radius_m: float | None,
    direction: str | None,
    category: str | None,
    provenance_filter: str | None,
) -> list[dict[str, Any]]:
    """The rows Find filters: with anchors, those in the requested relation
    to, within the radius of and in the direction from every anchor
    (``_anchored_candidates``); with none, every object (of the class and
    provenance state asked for)."""
    if anchors:
        return _anchored_candidates(ctx, anchors, relation, radius_m, direction)
    return _all_candidates(ctx, category, provenance_filter)


def _carries_every_word(ctx: ToolContext, fid: str, text_query: str) -> bool:
    """Whether the index row of ``fid`` carries every word of ``text_query``;
    a candidate with no index row carries none."""
    feat_info = ctx._feature_index.get(fid)
    if not feat_info:
        return False
    return _matches(text_query, _extract_searchable_text(feat_info["feature"]))


@dataclass(frozen=True)
class _ShapeFilter:
    """Find's orientation and size filters, which the fuzzy fallback's rows
    pass as well."""

    orientation_min: float | None
    orientation_max: float | None
    min_orientation_confidence: float | None
    min_cell_count: int | None
    max_cell_count: int | None

    def admits(self, ctx: ToolContext, cand: dict[str, Any]) -> bool:
        node = ctx.graph.nodes.get(cand["id"])
        if not _orientation_matches(
            node.orientation if node else None,
            node.orientation_confidence if node else 0.0,
            self.orientation_min,
            self.orientation_max,
            self.min_orientation_confidence,
        ):
            return False
        cc = cand.get("cell_count") or (node.cell_count if node else 0)
        if self.min_cell_count is not None and cc < self.min_cell_count:
            return False
        if self.max_cell_count is not None and cc > self.max_cell_count:
            return False
        return True


def _rank_by_relevance(
    ctx: ToolContext, rows: list[dict[str, Any]], query: str, colors: frozenset[str]
) -> None:
    """Sort ``rows`` in place, best first.

    Rows whose perceived colour (a detection's, or a map feature's read
    off its footprint) carries a queried colour word come first
    (``_color_rank``). Then field-weighted token coverage with IDF
    (``_score_candidate``): the deterministic ranker surfaces the right
    feature at the top even when a smaller named match competes with a large
    unrelated feature sharing a common token; cell_count is a small
    tiebreaker only. Within a relevance bucket (rounded to 0.01), prebake
    features (``buildings_*``, ``roads_*``; ``source_tier`` ending in
    ``_prebake``) rank ABOVE runtime SAM detections. The bucketing is small
    enough that a genuine higher-relevance SAM hit still wins; this only
    resolves indistinguishable ties in favor of the geometric ground truth.
    """
    q_norm = " ".join(str(query).lower().split())
    q_tokens = _tokenize(q_norm)
    idf = _tile_idf(ctx)

    def feature(cand: dict) -> dict | None:
        fid = cand.get("id")
        info = ctx._feature_index.get(fid) if fid else None
        return info.get("feature") if isinstance(info, dict) else None

    def is_prebake(cand: dict) -> int:
        tier = str(cand.get("source_tier") or "").lower()
        return 1 if tier.endswith("_prebake") else 0

    def colour(cand: dict, feat: dict | None) -> dict | None:
        # A map feature's colour is read off its footprint in flight and
        # lives on its graph node, never on its baked row.
        # A detection's index row already lists its colours most observed first.
        node = ctx.graph.nodes.get(cand.get("id"))
        if node is None or node.provenance != "prebaked" or "color" not in node.semantic_attributes:
            return feat
        attrs = node.semantic_attributes
        return {k: list(attrs.get(k) or {}) for k in ("color", "color_conf")}

    def sort_key(cand: dict) -> tuple[float, float, int, float]:
        feat = feature(cand)
        s = _score_candidate(q_tokens, q_norm, cand, feat, idf)
        return (_color_rank(colors, colour(cand, feat)), round(s, 2), is_prebake(cand), s)

    rows.sort(key=sort_key, reverse=True)


def _tag_provenance(
    ctx: ToolContext, rows: list[dict[str, Any]], provenance_filter: str | None
) -> list[dict[str, Any]]:
    """Stamp every row's ``provenance_state`` and keep the rows in the state
    ``provenance_filter`` asks for. Covers the anchored and fuzzy paths,
    which build candidates outside ``_all_candidates``."""
    graph = ctx.graph
    confirmed = ctx._prebake_confirmed
    want_state = (provenance_filter or "").strip().lower() or None
    tagged: list[dict[str, Any]] = []
    for cand in rows:
        node = graph.nodes.get(cand.get("id"))
        if node is None:
            tagged.append(cand)
            continue
        state = cand.get("provenance_state") or classify_node(node, confirmed)
        if want_state is not None and state != want_state:
            continue
        cand["provenance_state"] = state
        tagged.append(cand)
    return tagged


def _no_feature_carries(ctx: ToolContext, query: str, text_query: str) -> dict[str, Any]:
    """The one row an empty text search answers with: when one feature
    carries every word of the query, the other filters emptied the result;
    otherwise the query words no object's searchable text carries, which
    the caller drops and retries, or, when every word sits on some feature
    but on different ones, that no one feature carries them all."""
    texts = [
        _extract_searchable_text(info["feature"])
        for info in ctx._feature_index.values()
        if isinstance(info, dict) and isinstance(info.get("feature"), dict)
    ]
    if any(_matches(text_query, text) for text in texts):
        return {
            "note": "features carry every word of the query, but none passes the other filters",
            "query": query,
            "hint": (
                "relax the other filters (category, anchor/radius_m/direction/relation, "
                "orientation, size, provenance_filter) and search again"
            ),
        }
    unmatched = unmatched_query_tokens(text_query, texts)
    if not unmatched:
        return {
            "note": "no one feature carries every word of the query",
            "query": query,
            "hint": "search the words separately, or drop one",
        }
    return {
        "note": "some query words are on no feature",
        "query": query,
        "tokens_matching_nothing": unmatched,
        "hint": (
            "drop those words and search again, or filter by category= "
            "and anchor_feature_id= instead of by words"
        ),
    }


def _all_candidates(
    ctx: ToolContext,
    category: str | None = None,
    provenance_filter: str | None = None,
) -> list[dict[str, Any]]:
    """Generate candidates over the one world-state surface.

    Iterates :func:`iter_unified_nodes`: every node is tagged
    ``provenance_state`` (``prior`` / ``prior_confirmed`` / ``runtime``).
    A detection is its own ``runtime`` row beside the map feature it
    sits on. ``provenance_filter`` (one of the three states) restricts
    the set.
    """
    candidates: list[dict[str, Any]] = []
    categories: tuple[str, ...] | None
    if category:
        categories = _resolve_category_label(ctx, category)
        if not categories:
            # A category the tile does not hold keeps nothing.
            return []
    else:
        categories = None  # no filter; accept every class present in the graph

    want_state = (provenance_filter or "").strip().lower() or None

    for fid, node, state, evidence in iter_unified_nodes(ctx.graph):
        if categories is not None and node.class_name not in categories:
            continue
        if want_state is not None and state != want_state:
            continue
        entry: dict[str, Any] = {
            "id": fid,
            "category": node.class_name,
            "cell_count": node.cell_count,
            "provenance_state": state,
        }
        name = node.name
        if name:
            entry["name"] = name
        if state in (PRIOR_CONFIRMED, RUNTIME):
            if evidence.get("observation_count"):
                entry["observation_count"] = evidence["observation_count"]
            if evidence.get("confidence"):
                entry["confidence"] = round(float(evidence["confidence"]), 3)
        feat_info = ctx._feature_index.get(fid)
        if feat_info:
            raw = feat_info["feature"]
            for k in _SEARCH_FEATURES_PASTE_WHITELIST:
                if k in raw and k not in entry:
                    entry[k] = raw[k]
        candidates.append(entry)

    return candidates


def _resolve_category_label(ctx: ToolContext, requested: str) -> tuple[str, ...]:
    """Match a user-supplied category label to the tile's actual classes.

    Order:
      1. Exact case-sensitive match against graph class names.
      2. Case-insensitive exact match.
      3. Singular/plural normalized match (see ``_normalize_category_label``).
      4. Substring match (either direction) on normalized names.
    Returns the tuple of class names on the tile that resolved. Empty when
    nothing matches; callers return empty results in that case.

    Resolves class names against the one world-state graph
    (``ctx.graph``), spanning prior and detected nodes alike.

    Open-vocab by construction: we never hardcode a list of valid labels.
    """
    classes_present = {node.class_name for node in ctx.graph.nodes.values()}
    if not classes_present:
        return ()
    req = str(requested or "").strip()
    if not req:
        return ()

    matched: list[str] = []
    if req in classes_present:
        matched.append(req)
    else:
        lower_map: dict[str, str] = {}
        for cls in classes_present:
            lower_map.setdefault(cls.lower(), cls)
        if req.lower() in lower_map:
            matched.append(lower_map[req.lower()])
        else:
            norm_req = _normalize_category_label(req)
            for cls_lower, cls in lower_map.items():
                if _normalize_category_label(cls_lower) == norm_req:
                    matched.append(cls)
                    break
            if not matched:
                # Substring fallback; pick every class that either
                # contains or is contained in the requested label
                # (normalized). Lets "road" match "roadway" / "roads";
                # lets "residential_building" match "building".
                for cls_lower, cls in lower_map.items():
                    cls_norm = _normalize_category_label(cls_lower)
                    if norm_req in cls_norm or cls_norm in norm_req:
                        matched.append(cls)

    return tuple(dict.fromkeys(matched))  # dedupe, preserve order


def _normalize_category_label(raw: str) -> str:
    """Lowercase, strip and singularize a category label (``singularize``),
    so ``search_features(category='buildings')`` matches a graph whose
    class is ``building`` and the other way round."""
    return singularize(str(raw or "").strip().lower())


def _orientation_matches(
    angle: float | None,
    confidence: float,
    orient_min: float | None,
    orient_max: float | None,
    min_confidence: float | None,
) -> bool:
    """Check if a feature's orientation passes the filter.

    When orient_min > orient_max, wraps around the 0/180 boundary
    (e.g. min=160, max=20 matches north-south features near 0/180).
    """
    if min_confidence is not None and confidence < min_confidence:
        return False
    if orient_min is None and orient_max is None:
        return True
    if angle is None:
        return False
    lo = orient_min if orient_min is not None else 0.0
    hi = orient_max if orient_max is not None else 180.0
    if lo <= hi:
        return lo <= angle <= hi
    # Wrapped range: [lo, 180) union [0, hi]
    return angle >= lo or angle <= hi
