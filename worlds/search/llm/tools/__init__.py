"""Tile-querying tools for the parse-first reasoning engine's resolver.

Each tool operates on the tile's scene (``list[LabelMask]``) and spatial
graph. Tools are read-only and return JSON-serializable results.
"""

from __future__ import annotations

import copy
import json as _json
import logging
from typing import Any

from worlds.search.llm.tools.context import ToolContext, get_graph_summary
from worlds.search.llm.tools.find import search_features
from worlds.search.llm.tools.index import unmatched_query_tokens
from worlds.search.llm.tools.inspect_feature import axis_ends_rc, get_feature_context

_log = logging.getLogger(__name__)


def _anthropic_to_openai(schema: dict) -> dict:
    """Convert Anthropic tool schema to OpenAI function-calling format."""
    return {
        "type": "function",
        "function": {
            "name": schema["name"],
            "description": schema["description"],
            "parameters": schema["input_schema"],
        },
    }


TOOL_SCHEMAS: list[dict[str, Any]] = [
    # The tile line (``get_graph_summary``) is not a tool: the Interpret
    # packet opens with it.
    {
        "name": "search_features",
        "description": (
            "Search and filter the world-state surface (map prior plus "
            "in-flight detections; every result carries provenance_state: "
            "prior, prior_confirmed, or runtime). All parameters are optional "
            "and compose with AND logic — only features matching ALL provided "
            "criteria are returned. Provide at least one filter. Supports text "
            "search, category, orientation, size, spatial relationship, and "
            "provenance filters in any combination. An empty result is one "
            "note row whose tokens_matching_nothing names the query words no "
            "feature carries; drop them and search again."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "Text search across name and OSM tags. "
                        "All tokens must appear in the feature's metadata, "
                        "except colour words (white, gray, red, ...), which "
                        "rank matching rows first instead of filtering."
                    ),
                },
                "category": {
                    "type": "string",
                    "enum": [
                        "roads",
                        "water",
                        "buildings",
                        "pois",
                        "landuse",
                        "natural",
                        "leisure",
                        "parking",
                        "man_made",
                    ],
                    "description": "Restrict to one feature category.",
                },
                "provenance_filter": {
                    "type": "string",
                    "enum": ["prior", "prior_confirmed", "runtime"],
                    "description": (
                        "Restrict by provenance: prior (from the map), "
                        "runtime (detected in flight; its own row beside "
                        "the map feature it sits on), or prior_confirmed "
                        "(a map feature the drone has looked at, its colour "
                        "read off its footprint). Omit to span all three."
                    ),
                },
                "orientation_min": {
                    "type": "number",
                    "description": (
                        "Minimum orientation in degrees [0-180]. "
                        "0=north-south, 90=east-west. "
                        "If min > max, wraps around 0/180 boundary "
                        "(e.g. min=160, max=20 matches north-south features)."
                    ),
                },
                "orientation_max": {
                    "type": "number",
                    "description": "Maximum orientation in degrees [0-180].",
                },
                "min_orientation_confidence": {
                    "type": "number",
                    "description": (
                        "Minimum orientation confidence [0-1]. "
                        "Use 0.3+ to filter to directional/linear features."
                    ),
                },
                "min_cell_count": {
                    "type": "integer",
                    "description": "Minimum feature size in cells.",
                },
                "max_cell_count": {
                    "type": "integer",
                    "description": "Maximum feature size in cells.",
                },
                "anchor_feature_id": {
                    "oneOf": [
                        {"type": "string", "minLength": 1},
                        {
                            "type": "array",
                            "minItems": 1,
                            "items": {"type": "string", "minLength": 1},
                        },
                    ],
                    "description": (
                        "Feature ID (or list of feature IDs) to use as "
                        "spatial anchor(s). Enables relation, direction, "
                        "and radius_m filters. With a list, the filter "
                        "ANDs across every anchor — candidates must "
                        "satisfy the requested spatial constraint against "
                        "EVERY anchor in the list. Example: "
                        "``anchor_feature_id=[road_A_id, road_B_id], "
                        "relation='adjacent'`` returns buildings adjacent "
                        "to BOTH roads in a single call. Multi-anchor rows "
                        "additionally carry "
                        "``distance_m_by_anchor`` / "
                        "``bearing_deg_by_anchor`` / "
                        "``cardinal_direction_by_anchor`` keyed by anchor id."
                    ),
                },
                "relation": {
                    "type": "string",
                    "enum": ["contains", "overlaps", "adjacent"],
                    "description": (
                        "Spatial relationship to anchor. Hierarchy-aware: "
                        "adjacent includes overlaps and contains."
                    ),
                },
                "direction": {
                    "type": "string",
                    "enum": [
                        "north",
                        "south",
                        "east",
                        "west",
                        "northeast",
                        "southeast",
                        "southwest",
                        "northwest",
                    ],
                    "description": (
                        "Direction from anchor. Broad cardinals match "
                        "subcardinals (e.g. 'south' matches southeast too)."
                    ),
                },
                "radius_m": {
                    "type": "number",
                    "description": (
                        "Maximum distance from anchor in meters. "
                        "Only used with anchor_feature_id."
                    ),
                },
            },
            "required": [],
        },
    },
    {
        "name": "get_feature_context",
        "description": (
            "Get one feature's metadata and its spatial relations to other "
            "features. The default call returns ONLY canonical relations "
            "(contains / overlaps / adjacent) bucketed under `relations.*` "
            "alongside the feature's centroid, bbox, orientation, tags, and "
            "for a long feature `ends_xy`, its two ends in world metres. "
            "These are the cheap, bounded set. Three opt-in modes expose "
            "more: pass `within_m` to get distance-sorted proximity neighbours "
            "(capped by `within_top_k`, optionally filtered by category); "
            "pass `related_to=['<id-or-name>', ...]` to look up this "
            "feature's relation to specific named features; pass "
            "`include_short_side_neighbors=true` only for 'across from X' "
            "intents on oriented features. Pass `frame_facing` (a feature "
            "id, a feature name, or a cardinal word) to fold the scene into "
            "this feature's frame: every nearby feature gets signed "
            "`forward_m` / `left_m` in that frame plus a `frame_meta` tag "
            "stating the resolved frame-of-reference. Read "
            "`frame_meta.frame_of_reference` before trusting any side or "
            "order. If the result exceeds the tool size cap, you will "
            "receive a truncation summary with a hint to narrow the query."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "feature_id": {
                    "type": "string",
                    "description": "Feature ID (e.g. 'roads_5', 'water_0').",
                },
                "include_relations": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "enum": ["contains", "overlaps", "adjacent"],
                    },
                    "description": (
                        "Subset of canonical relations to include in the "
                        "`relations` bucket. Default: all three."
                    ),
                },
                "within_m": {
                    "type": "number",
                    "description": (
                        "Opt-in proximity radius in metres. Without this, NO "
                        "proximity (centroid-distance) neighbours are returned. "
                        "Set this only when you need to enumerate nearby "
                        "neighbours that are not contained / overlapping / "
                        "adjacent. Example: within_m=80 with within_top_k=10."
                    ),
                },
                "within_top_k": {
                    "type": "integer",
                    "description": (
                        "Maximum proximity entries returned, sorted by "
                        "distance ascending. Default 20."
                    ),
                },
                "within_categories": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Optional category filter for the proximity list "
                        "(case-insensitive match against neighbour "
                        "class_name). Only applies when `within_m` is set."
                    ),
                },
                "related_to": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Look up this feature's relation to each named "
                        "feature. Each entry is tried as a feature_id first, "
                        "then falls back to a case-insensitive name match. "
                        "The response includes a `related` dict keyed by the "
                        "original query; misses return {error: 'not found'}."
                    ),
                },
                "related_to_radius_m": {
                    "type": "number",
                    "description": (
                        "Bound the fallback name-search radius in metres "
                        "when `related_to` entries are not direct ids. "
                        "Default 200, cap 500."
                    ),
                },
                "include_short_side_neighbors": {
                    "type": "boolean",
                    "description": (
                        "When true and the feature is oriented, include a "
                        "`short_side_neighbors` dict that buckets neighbours "
                        "by which short-side wedge they fall on. Useful for "
                        "'across from X' / 'opposite X' phrasings."
                    ),
                },
                "frame_facing": {
                    "type": "string",
                    "description": (
                        "Fold the scene into this feature's frame. Value is "
                        "a feature id, a feature name, or a cardinal word "
                        "(north/east/...) that defines 'forward'. Returns "
                        "`frame_meta` (resolved frame_of_reference: relative "
                        "| intrinsic | absolute | underdetermined, plus the "
                        "forward bearing) and `frame_neighbors` (each nearby "
                        "feature's signed forward_m / left_m in that frame). "
                        "It does not label side, order, or betweenness — "
                        "derive those from the numbers. With no facing the "
                        "feature's own axis is used (intrinsic) when it is "
                        "oriented, else the frame is underdetermined and no "
                        "neighbours are projected."
                    ),
                },
            },
            "required": ["feature_id"],
        },
    },
]


# OpenAI function-calling format for graph tools
OPENAI_GRAPH_TOOLS: list[dict] = [_anthropic_to_openai(s) for s in TOOL_SCHEMAS]


# Per-tool hint shown in truncation summaries when a tool result exceeds
# ``_DISPATCH_MAX_CHARS``. Hints are tool-specific so the model can re-call with
# the correct levers; future regressions surface as a logged truncation summary
# instead of a 400 from the serve (the prior failure mode on dense tiles like
# ``birmingham_block_3::0#326``, where ``get_feature_context`` returned 2.1 MB).
_DISPATCH_MAX_CHARS = 16384


# Tools whose raw answer is stable for one compile pass: the pass reads one
# graph state from one pose, so a repeat call returns the same answer.
_CACHEABLE_TOOLS: frozenset[str] = frozenset({"search_features", "get_feature_context"})


_TOOL_TRUNCATION_HINTS: dict[str, str] = {
    "get_feature_context": (
        "Re-call without within_m, narrow include_relations to a single bucket "
        "(e.g. ['contains']), drop frame_facing or pair it with a narrower "
        "related_to set, or query specific neighbours via "
        "related_to=['<id-or-name>']."
    ),
    "search_features": (
        "Tighten the query (add category, raise min_cell_count, narrow "
        "radius_m, or set provenance_filter) so the result set drops "
        "below the cap."
    ),
}


_TOOL_SCHEMA_HINTS: dict[str, str] = {
    "get_feature_context": (
        "id, name, category, source_tier, centroid, bbox, orientation, "
        "long_axis_bearing, long_axis_direction, short_side_bearings, "
        "short_side_directions, ends_xy, tags, relations{contains,overlaps,adjacent}, "
        "proximity[], related{}, short_side_neighbors{}, "
        "frame_meta{frame_of_reference,forward_bearing_deg}, "
        "frame_neighbors[{neighbor,forward_m,left_m}], geo, view_frame"
    ),
    "search_features": (
        "list[{id, category, cell_count, provenance_state, name?, geo?, "
        "source_tier?, sam_label?}] or, when empty, "
        "[{note, query, tokens_matching_nothing, hint}]"
    ),
}


# Per-tool key order for the reorder pass. Unknown tools fall back to the
# generic primitives-first heuristic in ``_reorder_dict``. The pseudo-key
# ``_search_feature`` applies to *items* inside ``search_features``'
# list result.
_TOOL_KEY_ORDER: dict[str, tuple[str, ...]] = {
    "get_feature_context": (
        "id",
        "name",
        "category",
        "source_tier",
        "cell_count",
        "centroid",
        "bbox",
        "geo",
        "orientation",
        "orientation_confidence",
        "long_axis_bearing",
        "long_axis_direction",
        "short_side_bearings",
        "short_side_directions",
        "frame_meta",
        "frame_neighbors",
        "view_frame",
        "tags",
        "relations",
        "proximity",
        "related",
        "short_side_neighbors",
        "_seen_at_turn",
        "_truncated",
    ),
    "_search_feature": (
        "id",
        "category",
        "name",
        "cell_count",
        "distance_m",
        "bearing_deg",
        "cardinal_direction",
        "direction",
        "distance_m_by_anchor",
        "bearing_deg_by_anchor",
        "cardinal_direction_by_anchor",
        "geo",
        "source_tier",
        "_seen_at_turn",
    ),
}


def _get_dispatch_state(ctx: ToolContext) -> dict[str, Any]:
    """Per-ctx state for turn tracking and the seen-entity registry.

    Attached as a non-field attribute on the ToolContext instance so the
    state lifetime matches the ctx (a fresh ctx is built per compile()
    call).
    """
    state = getattr(ctx, "_dispatch_state", None)
    if state is None:
        state = {"turn": 0, "seen": {}}
        try:
            object.__setattr__(ctx, "_dispatch_state", state)
        except (AttributeError, TypeError):
            return state
    return state


def _reorder_dict(d: dict[str, Any], order: tuple[str, ...] | None) -> dict[str, Any]:
    """Reorder a dict per ``order``; unknown keys keep insertion order at end.

    With no order given, falls back to "primitives first, dicts next, lists
    last." Preserves Python's dict insertion-order contract so the JSON
    serializer emits keys in the chosen order; short primitives before
    arrays reduce forgetting in the model's read pass.
    """
    if not isinstance(d, dict):
        return d
    if order is None:
        prim: list[tuple[str, Any]] = []
        deep_d: list[tuple[str, Any]] = []
        deep_l: list[tuple[str, Any]] = []
        for k, v in d.items():
            if isinstance(v, list):
                deep_l.append((k, v))
            elif isinstance(v, dict):
                deep_d.append((k, v))
            else:
                prim.append((k, v))
        return dict(prim + deep_d + deep_l)
    out: dict[str, Any] = {}
    seen_keys: set[str] = set()
    for k in order:
        if k in d:
            out[k] = d[k]
            seen_keys.add(k)
    for k, v in d.items():
        if k not in seen_keys:
            out[k] = v
    return out


def _collect_ids(result: Any, out: list[str]) -> None:
    """Walk a tool result and collect IDs likely to be re-queried.

    Treats ``id``, ``neighbor``, ``neighbor_id`` as primary entity keys, plus
    every string in a ``feature_ids`` list. Feeds the seen-at-turn registry.
    """
    if isinstance(result, dict):
        for k, v in result.items():
            if k in ("id", "neighbor", "neighbor_id") and isinstance(v, str):
                out.append(v)
            elif k == "feature_ids" and isinstance(v, list):
                for fid in v:
                    if isinstance(fid, str):
                        out.append(fid)
            else:
                _collect_ids(v, out)
    elif isinstance(result, list):
        for item in result:
            _collect_ids(item, out)


def _tag_seen(result: Any, seen: dict[str, int]) -> None:
    """Annotate dicts whose ``id`` is in ``seen`` with ``_seen_at_turn``.

    Tags only entity-bearing dicts (those carrying an ``id`` key); the result
    envelope itself is not tagged.
    """
    if isinstance(result, dict):
        fid = result.get("id")
        if isinstance(fid, str) and fid in seen:
            result["_seen_at_turn"] = seen[fid]
        for v in result.values():
            _tag_seen(v, seen)
    elif isinstance(result, list):
        for item in result:
            _tag_seen(item, seen)


def _format_tool_result(name: str, result: Any, ctx: ToolContext) -> Any:
    """Reorder dict keys and tag already-seen entities."""
    if not isinstance(result, (dict, list)):
        return result

    state = _get_dispatch_state(ctx)
    seen: dict[str, int] = state["seen"]
    current_turn: int = int(state.get("turn", 0))

    # Tag entities seen in prior turns *before* recording this turn's IDs,
    # so the first appearance of an entity is not self-tagged.
    _tag_seen(result, dict(seen))

    new_ids: list[str] = []
    _collect_ids(result, new_ids)
    for fid in new_ids:
        if fid not in seen:
            seen[fid] = current_turn

    if isinstance(result, dict):
        return _reorder_dict(result, _TOOL_KEY_ORDER.get(name))
    item_order: tuple[str, ...] | None = None
    if name == "search_features":
        item_order = _TOOL_KEY_ORDER.get("_search_feature")
    return [
        _reorder_dict(item, item_order) if isinstance(item, dict) else item
        for item in result
    ]


def _summarise_truncation(name: str, args: dict, payload_size: int) -> dict:
    summary: dict[str, Any] = {
        "truncated": True,
        "tool": name,
        "actual_size": payload_size,
        "returned_size": 0,
        "limit": _DISPATCH_MAX_CHARS,
        "hint": _TOOL_TRUNCATION_HINTS.get(
            name, "Narrow the query so the result fits within the limit."
        ),
    }
    schema_hint = _TOOL_SCHEMA_HINTS.get(name)
    if schema_hint:
        summary["schema_hint"] = schema_hint
    fid = args.get("feature_id") if isinstance(args, dict) else None
    if isinstance(fid, str):
        summary["feature_id"] = fid
    return summary


def dispatch_tool(ctx: ToolContext, name: str, args: dict) -> str:
    """Execute a graph tool by name. Returns a compact JSON string.

    Reorders the result (primitives before arrays, derived spatial fields
    before nested relations), tags re-emitted entities with ``_seen_at_turn``,
    and serialises compactly. Wraps every dispatch in a 16 KB char cap;
    oversize payloads are replaced with a structured truncation summary that
    names the tool, the actual serialised size, a schema hint, and a
    tool-specific recall hint so the model can re-call with narrower
    parameters.

    When ``ctx.tool_result_cache`` is set and ``name`` is in
    ``_CACHEABLE_TOOLS``, a hit reuses the pass's raw answer, and the
    tags, ordering and cap are applied for this ctx as on a live call, so
    cached and live calls are byte-identical.
    """
    state = _get_dispatch_state(ctx)
    state["turn"] = int(state.get("turn", 0)) + 1

    cache = ctx.tool_result_cache
    counters = ctx.tool_cache_counters
    cache_key: tuple[str, str, str] | None = None
    if cache is not None and name in _CACHEABLE_TOOLS and ctx.tile_name:
        try:
            args_key = _json.dumps(
                args or {}, sort_keys=True, separators=(",", ":"), default=str
            )
        except (TypeError, ValueError):
            args_key = None
        if args_key is not None:
            cache_key = (ctx.tile_name, name, args_key)

    hit = cache.get(cache_key) if cache_key is not None else None
    if hit is not None:
        if counters is not None:
            counters["hits"] = int(counters.get("hits", 0)) + 1
        result = copy.deepcopy(hit)
    else:
        if cache_key is not None and counters is not None:
            counters["misses"] = int(counters.get("misses", 0)) + 1
        result = _dispatch_tool_inner(ctx, name, args)
        if cache_key is not None:
            # The raw answer, before this ctx's tags mutate it in place.
            cache[cache_key] = copy.deepcopy(result)
    result = _format_tool_result(name, result, ctx)

    separators = (",", ":")
    try:
        serialised = _json.dumps(result, default=str, separators=separators)
    except (TypeError, ValueError) as e:
        _log.error("dispatch_tool: serialise of %r failed: %s", name, e)
        err = {
            "truncated": True,
            "tool": name,
            "error": "result not JSON-serialisable",
            "hint": "Tool returned a non-serialisable object; report to maintainers.",
        }
        return _json.dumps(err, separators=separators)
    if len(serialised) > _DISPATCH_MAX_CHARS:
        _log.error(
            "dispatch_tool: %s returned %d chars (limit %d); replacing with truncation summary",
            name,
            len(serialised),
            _DISPATCH_MAX_CHARS,
        )
        summary = _summarise_truncation(name, args, len(serialised))
        serialised = _json.dumps(summary, default=str, separators=separators)
    return serialised


def _dispatch_tool_inner(ctx: ToolContext, name: str, args: dict) -> Any:
    if name == "search_features":
        return search_features(
            ctx,
            query=args.get("query"),
            category=args.get("category"),
            orientation_min=args.get("orientation_min"),
            orientation_max=args.get("orientation_max"),
            min_orientation_confidence=args.get("min_orientation_confidence"),
            min_cell_count=args.get("min_cell_count"),
            max_cell_count=args.get("max_cell_count"),
            anchor_feature_id=args.get("anchor_feature_id"),
            relation=args.get("relation"),
            direction=args.get("direction"),
            radius_m=args.get("radius_m"),
            provenance_filter=args.get("provenance_filter"),
        )
    elif name == "get_feature_context":
        return get_feature_context(
            ctx,
            args["feature_id"],
            include_relations=args.get("include_relations"),
            within_m=args.get("within_m"),
            within_top_k=args.get("within_top_k"),
            within_categories=args.get("within_categories"),
            related_to=args.get("related_to"),
            related_to_radius_m=args.get("related_to_radius_m"),
            include_short_side_neighbors=args.get("include_short_side_neighbors"),
            frame_facing=args.get("frame_facing"),
        )
    else:
        return {"error": f"Unknown tool: {name}"}


__all__ = [
    "OPENAI_GRAPH_TOOLS",
    "ToolContext",
    "axis_ends_rc",
    "dispatch_tool",
    "get_feature_context",
    "get_graph_summary",
    "search_features",
    "unmatched_query_tokens",
]
