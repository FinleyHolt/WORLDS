"""Find (``search_features``): the objects matching a description.

Paper §III-B: Find returns the identifiers of objects matching a
description, filtered by name, tag, class, provenance (prior or runtime),
size, and spatial relation to one or more anchors. Every filter is optional
and they compose by AND. A call takes its candidates (every object, or the
ones related to the anchors: ``anchors``), keeps those that pass the class,
text, orientation and size filters, and ranks them (``index``); a text
query with no anchor that keeps nothing is tried again fuzzily (``fuzzy``).
Every row carries its ``provenance_state``: ``prior``, ``prior_confirmed``
(a prior the drone has looked at) or ``runtime``. A text search that finds
nothing answers with one row naming the query words no object carries.
"""

from __future__ import annotations

from typing import Any

from worlds.search.llm.tools.anchors import (
    _direction_candidates_multi,
    _normalize_anchor_ids,
    _proximity_candidates_multi,
    _spatial_candidates_multi,
)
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
    and the rest follow in relevance order. v2 measured a hard colour cut
    dropping the ground truth: the pixel colour of the target car
    disagrees with the cue word on a large share of episodes, so a filter
    on it removes the answer from the candidate set.
    """
    has_filter = any(
        v is not None
        for v in [
            query,
            category,
            orientation_min,
            orientation_max,
            min_orientation_confidence,
            min_cell_count,
            max_cell_count,
            anchor_feature_id,
            relation,
            direction,
            radius_m,
            provenance_filter,
        ]
    )
    if not has_filter:
        return [{"error": "Provide at least one filter parameter."}]

    anchors = _normalize_anchor_ids(ctx, anchor_feature_id)
    text_query, q_colors = _split_color_words(query) if query else ("", frozenset())

    # Phase 1: candidate generation
    if anchors and relation:
        candidates = _spatial_candidates_multi(ctx, anchors, relation, direction)
    elif anchors and radius_m is not None:
        candidates = _proximity_candidates_multi(ctx, anchors, radius_m)
    elif anchors and direction:
        candidates = _direction_candidates_multi(ctx, anchors, direction)
    elif anchors:
        # Anchor(s) without relation/radius/direction; default to within 200m
        candidates = _proximity_candidates_multi(ctx, anchors, 200.0)
    else:
        candidates = _all_candidates(ctx, category, provenance_filter)

    # Phase 2: filter pipeline (AND composition)
    resolved_categories: tuple[str, ...] | None = (
        _resolve_category_label(ctx, category) if category else None
    )
    results: list[dict[str, Any]] = []
    for cand in candidates:
        node = ctx.graph.nodes.get(cand["id"]) if ctx.graph else None

        # Category filter, open-vocab: the user's requested label may
        # differ from the tile's actual class name (plural/singular/case/
        # partial). Match against the resolved tuple, not by raw equality.
        if category:
            if not resolved_categories:
                continue
            if cand.get("category") not in resolved_categories:
                continue

        # Text filter (colour words excluded: they order, never drop)
        if text_query:
            feat_info = ctx._feature_index.get(cand["id"])
            if feat_info:
                searchable = _extract_searchable_text(feat_info["feature"])
                if not _matches(text_query, searchable):
                    continue
            else:
                continue

        # Orientation filter
        if not _orientation_matches(
            node.orientation if node else None,
            node.orientation_confidence if node else 0.0,
            orientation_min,
            orientation_max,
            min_orientation_confidence,
        ):
            continue

        # Size filter
        cc = cand.get("cell_count") or (node.cell_count if node else 0)
        if min_cell_count is not None and cc < min_cell_count:
            continue
        if max_cell_count is not None and cc > max_cell_count:
            continue

        results.append(cand)

    # Rank by field-weighted token coverage with IDF; see _score_candidate.
    # The deterministic ranker surfaces the right feature at the top even
    # when a smaller named match competes with a large unrelated feature
    # sharing a common token. cell_count is a small tiebreaker only.
    # Within a relevance bucket (rounded to 0.01), prebake features
    # (``buildings_*``, ``roads_*``; ``source_tier`` ending in
    # ``_prebake``) rank ABOVE runtime SAM detections. The
    # bucketing is small enough that a genuine higher-relevance SAM hit
    # still wins; this only resolves indistinguishable ties in favor
    # of the geometric ground truth.
    if query:
        q_norm = " ".join(str(query).lower().split())
        q_tokens = _tokenize(q_norm)
        idf = _tile_idf(ctx)

        def _rank(cand: dict) -> float:
            fid = cand.get("id")
            info = ctx._feature_index.get(fid) if fid else None
            feat = info.get("feature") if isinstance(info, dict) else None
            return _score_candidate(q_tokens, q_norm, cand, feat, idf)

        def _is_prebake(cand: dict) -> int:
            tier = str(cand.get("source_tier") or "").lower()
            return 1 if tier.endswith("_prebake") else 0

        def _color(cand: dict) -> float:
            info = ctx._feature_index.get(cand.get("id"))
            feat = info.get("feature") if isinstance(info, dict) else None
            return _color_rank(q_colors, feat)

        def _sort_key(cand: dict) -> tuple[float, float, int, float]:
            s = _rank(cand)
            return (_color(cand), round(s, 2), _is_prebake(cand), s)

        results.sort(key=_sort_key, reverse=True)

    results = results[:_MAX_RESULTS]

    # Phase 3: fuzzy fallback for text queries with no spatial anchor
    if not results and query and not anchors:
        fuzzy = _fuzzy_search_features(ctx, query, category)
        # Re-apply non-text filters on fuzzy results
        for cand in fuzzy:
            node = ctx.graph.nodes.get(cand["id"]) if ctx.graph else None
            if not _orientation_matches(
                node.orientation if node else None,
                node.orientation_confidence if node else 0.0,
                orientation_min,
                orientation_max,
                min_orientation_confidence,
            ):
                continue
            cc = cand.get("cell_count") or (node.cell_count if node else 0)
            if min_cell_count is not None and cc < min_cell_count:
                continue
            if max_cell_count is not None and cc > max_cell_count:
                continue
            results.append(cand)
        results = results[:_MAX_RESULTS]

    # Provenance post-pass (covers the spatial / proximity / direction
    # paths that build candidates outside _all_candidates): tag every
    # row, then apply the optional provenance filter.
    graph = ctx.graph
    confirmed = ctx._prebake_confirmed
    want_state = (provenance_filter or "").strip().lower() or None
    tagged: list[dict[str, Any]] = []
    for cand in results:
        if "error" in cand:
            tagged.append(cand)
            continue
        node = graph.nodes.get(cand.get("id")) if graph else None
        if node is None:
            tagged.append(cand)
            continue
        state = cand.get("provenance_state") or classify_node(node, confirmed)
        if want_state is not None and state != want_state:
            continue
        cand["provenance_state"] = state
        tagged.append(cand)
    if not tagged and text_query:
        texts = (
            _extract_searchable_text(info["feature"])
            for info in ctx._feature_index.values()
            if isinstance(info, dict) and isinstance(info.get("feature"), dict)
        )
        unmatched = unmatched_query_tokens(text_query, texts)
        return [
            {
                "note": "no feature carries every word of the query",
                "query": query,
                "tokens_matching_nothing": unmatched,
                "hint": (
                    "drop those words and search again, or filter by category= "
                    "and anchor_feature_id= instead of by words"
                ),
            }
        ]
    return tagged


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
    if not ctx.graph:
        return []
    candidates: list[dict[str, Any]] = []
    categories: tuple[str, ...] | None
    if category:
        categories = _resolve_category_label(ctx, category)
        if not categories:
            # Requested a category that doesn't exist on the tile; return
            # empty rather than scanning the whole graph. Consistent with
            # the prior behaviour of the exact-match filter.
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
            "category": getattr(node, "class_name", ""),
            "cell_count": getattr(node, "cell_count", 0),
            "provenance_state": state,
        }
        name = getattr(node, "name", None)
        if name:
            entry["name"] = name
        geo = getattr(node, "geo", None)
        if geo:
            entry["geo"] = list(geo)
        if state in (PRIOR_CONFIRMED, RUNTIME):
            if evidence.get("sam_label"):
                entry["sam_label"] = evidence["sam_label"]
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
    classes_present = (
        {node.class_name for node in ctx.graph.nodes.values()} if ctx.graph else set()
    )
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
    """Lowercase + strip a trailing plural ``s``/``es``/``ies``.

    Used to match user-supplied category labels against the tile's actual
    class names in a tolerant way, so ``search_features(category='buildings')``
    matches a graph whose class is ``building``.
    """
    s = str(raw or "").strip().lower()
    if not s:
        return s
    if s.endswith("ies") and len(s) > 3:
        return s[:-3] + "y"
    if s.endswith("es") and len(s) > 2:
        return s[:-2]
    if s.endswith("s") and len(s) > 1:
        return s[:-1]
    return s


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
