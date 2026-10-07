"""The two tools as the model is served them.

``TOOL_SCHEMAS`` states each tool's name, description and arguments;
``OPENAI_GRAPH_TOOLS`` is the same in the chat endpoint's function-calling
shape, which the Reasoners and the Examiner send with their tool turns. The
text is served verbatim, so an edit here is a prompt change.
"""

from __future__ import annotations

from typing import Any

from worlds.search.llm.tools.inspect_feature import _MIN_AXIS_CONF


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
            "provenance filters in any combination. An empty text search is "
            "one note row: its tokens_matching_nothing names the query words "
            "no feature carries (drop them and search again); when the words "
            "sit on different features, it says no one feature carries them "
            "all; when one feature carries every word, it says the other "
            "filters emptied the result."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "Text search across names and tag values (map features "
                        "and detected objects). "
                        "All tokens must appear in the feature's metadata, "
                        "except colour words (white, gray, red, ...), which "
                        "rank matching rows first instead of filtering. When "
                        "no row passes every filter and no anchor is given, "
                        "the search is retried fuzzily: up to 5 rows "
                        "matching only some of the words (or a near "
                        "spelling, an abbreviation or an OSM synonym), each "
                        "with a `score` from 0 to 1."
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
                        f"{_MIN_AXIS_CONF:g} or more keeps the oriented "
                        "(directional/linear) features, the ones "
                        "get_feature_context gives a long axis."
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
                        "Direction from anchor. Each direction also "
                        "matches the one on either side of it (e.g. 'south' "
                        "matches southeast and southwest; 'northeast' "
                        "matches north and east)."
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
            "alongside the feature's grid `centroid` and its `world_xy` "
            "(world metres), orientation, tags, the `color` read off "
            "the footprint of a map feature the drone has looked at, and, "
            "when the feature is oriented (orientation_confidence "
            f"{_MIN_AXIS_CONF:g} or more), its long axis and `ends_xy`, its "
            "two ends in world metres. "
            "These are the cheap, bounded set. Three opt-in modes expose "
            "more: pass `within_m` to get distance-sorted proximity neighbours "
            "(capped by `within_top_k`, optionally filtered by category); "
            "pass `related_to=['<id-or-name>', ...]` to look up this "
            "feature's relation to specific named features; pass "
            "`include_across_neighbors=true` only for 'across from X' "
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
                "include_across_neighbors": {
                    "type": "boolean",
                    "description": (
                        "When true and the feature is oriented, include an "
                        "`across_neighbors` dict that buckets neighbours by "
                        "which side of the feature's long axis they fall on "
                        "(north and south of an east-west road). Useful for "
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
                        "derive those from the numbers. A value that "
                        "resolves to no feature and no cardinal uses the "
                        "feature's own axis (intrinsic) when it is "
                        "oriented, else the frame is underdetermined and no "
                        "neighbours are projected."
                    ),
                },
            },
            "required": ["feature_id"],
        },
    },
]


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


# OpenAI function-calling format for graph tools
OPENAI_GRAPH_TOOLS: list[dict] = [_anthropic_to_openai(s) for s in TOOL_SCHEMAS]
