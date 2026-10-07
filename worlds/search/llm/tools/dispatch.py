"""A tool call by name, and the JSON string the model reads back.

``dispatch_tool`` runs Find or Inspect for one tool call, in two steps a
tool turn's dispatcher can split: :func:`tool_answer`, the raw answer,
which the calls of one turn compute together, and
:func:`render_tool_answer`, which the turn applies in the model's call
order. Its numbers are rounded (``_SERVED_DECIMALS``); its keys come in a
fixed order per tool (``_TOOL_KEY_ORDER``); a row an earlier call of the
same reader returned is tagged ``_seen_in_call``, the number of that
reader's call that first returned it (``ToolContext.dispatch_state``); the
JSON is compact; and past ``_DISPATCH_MAX_CHARS`` the answer is replaced by a
summary naming the tool, the size, the result's shape and how to narrow the
call. The Reasoners of one compile pass share a cache of raw answers:
the pass reads one graph state from one pose, so a repeat call is answered
from it, then tagged and capped for its caller as a live call is.
"""

from __future__ import annotations

import copy
import json as _json
import logging
from typing import Any

from worlds.search.llm.tools.context import ToolContext
from worlds.search.llm.tools.find import search_features
from worlds.search.llm.tools.inspect_feature import get_feature_context

_log = logging.getLogger(__name__)


# The cap on one serialised answer. Past it the answer is a truncation
# summary carrying a tool-specific hint (``_TOOL_TRUNCATION_HINTS``), so the
# model can re-call with the right levers, and an oversize result is a
# logged summary instead of a 400 from the serve (the failure mode on dense
# tiles like ``birmingham_block_3::0#326``, where ``get_feature_context``
# returned 2.1 MB).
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


# Per-tool key order for the reorder pass: every key an answer can carry,
# in the order it is served; any other tool's answer keeps its own order.
# The pseudo-key ``_search_feature`` applies to *items* inside
# ``search_features``' list result. The truncation summary's schema hint
# names these keys.
_TOOL_KEY_ORDER: dict[str, tuple[str, ...]] = {
    "get_feature_context": (
        "id",
        "name",
        "category",
        "source_tier",
        "cell_count",
        "centroid",
        "orientation",
        "orientation_confidence",
        "long_axis_bearing",
        "long_axis_direction",
        "across_bearings",
        "across_directions",
        "frame_meta",
        "frame_neighbors",
        "from_drone",
        "tags",
        "relations",
        "proximity",
        "related",
        "across_neighbors",
        "_seen_in_call",
        "_truncated",
        "provenance_state",
        "world_xy",
        "cells_extent_m",
        "ends_xy",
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
        "source_tier",
        "_seen_in_call",
        "relation",
        "overlap_fraction",
        "overlap_quality",
        "tags",
        "score",
        "provenance_state",
        "observation_count",
        "confidence",
    ),
}


# The decimals a served number carries, by its key (a list's numbers carry
# its key's); every other float, metres and degrees, carries
# ``_DEFAULT_DECIMALS``. The render applies them, so the tools rank and sort
# at full precision and the model never reads the float32 noise of a baked
# edge (``18.399999618530273`` for 18.4 m).
_SERVED_DECIMALS: dict[str, int] = {
    "overlap_fraction": 3,
    "orientation_confidence": 3,
    "axis_confidence": 3,
    "confidence": 3,
    "score": 2,
    "world_xy": 2,
}
_DEFAULT_DECIMALS = 1


def _keys_hint(order: tuple[str, ...]) -> str:
    """``{k1, k2, ...}``: the data keys of a key order, its tags left out."""
    return "{" + ", ".join(k for k in order if not k.startswith("_")) + "}"


# The result's shape, which a truncation summary names: the keys an answer
# can carry.
_TOOL_SCHEMA_HINTS: dict[str, str] = {
    "get_feature_context": _keys_hint(_TOOL_KEY_ORDER["get_feature_context"]),
    "search_features": (
        f"list[{_keys_hint(_TOOL_KEY_ORDER['_search_feature'])}] or, when empty, "
        "[{note, query, tokens_matching_nothing, hint}]"
    ),
}


def dispatch_tool(ctx: ToolContext, name: str, args: dict) -> str:
    """Execute a graph tool by name as the reader's next call. Returns a
    compact JSON string: :func:`render_tool_answer` of :func:`tool_answer`."""
    ctx.dispatch_state["call"] += 1
    return render_tool_answer(
        ctx, name, args, tool_answer(ctx, name, args), call_no=ctx.dispatch_state["call"]
    )


def tool_answer(ctx: ToolContext, name: str, args: dict) -> Any:
    """The tool's raw answer, before any tag. Reads the graph and the pass's
    memo only, so the calls of one turn may run it together.

    When ``ctx.tool_result_cache`` is set and ``name`` is in
    ``_CACHEABLE_TOOLS``, a hit reuses the pass's raw answer, so cached
    and live calls render byte-identically.
    """
    cache = ctx.tool_result_cache
    counters = ctx.tool_cache_counters
    cache_key: tuple[str, str, str] | None = None
    if cache is not None and name in _CACHEABLE_TOOLS:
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
        return copy.deepcopy(hit)
    if cache_key is not None and counters is not None:
        counters["misses"] = int(counters.get("misses", 0)) + 1
    result = _dispatch_tool_inner(ctx, name, args)
    if cache_key is not None:
        # The raw answer, before the render's tags mutate it in place.
        cache[cache_key] = copy.deepcopy(result)
    return result


def render_tool_answer(
    ctx: ToolContext, name: str, args: dict, result: Any, *, call_no: int
) -> str:
    """The JSON string the model reads for one call's raw answer, the
    reader's ``call_no``-th tool call.

    Rounds its numbers (``_SERVED_DECIMALS``), tags rows an earlier call of
    the reader returned with ``_seen_in_call``, records the rows it returns
    as returned by ``call_no``, reorders the keys (``_TOOL_KEY_ORDER``) and
    serialises compactly; past the 16 KB cap the answer is a truncation summary that names the tool, the actual
    serialised size, a schema hint, and a tool-specific recall hint. It
    changes the reader's state, so a turn's calls render one at a time,
    in the model's order.
    """
    result = _format_tool_result(name, result, ctx, call_no)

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
            include_across_neighbors=args.get("include_across_neighbors"),
            frame_facing=args.get("frame_facing"),
        )
    else:
        return {"error": f"Unknown tool: {name}"}


def _format_tool_result(name: str, result: Any, ctx: ToolContext, call_no: int) -> Any:
    """Round the numbers, reorder dict keys and tag already-returned rows."""
    if not isinstance(result, (dict, list)):
        return result
    result = _rounded(result)

    seen: dict[str, int] = ctx.dispatch_state["seen"]
    # Tag rows earlier calls returned *before* recording this call's rows,
    # so a row's first return is not self-tagged.
    _tag_seen(result, dict(seen))

    new_ids: list[str] = []
    _collect_ids(result, new_ids)
    for fid in new_ids:
        seen.setdefault(fid, call_no)

    if isinstance(result, dict):
        return _reorder_dict(result, _TOOL_KEY_ORDER.get(name, ()))
    item_order = _TOOL_KEY_ORDER["_search_feature"] if name == "search_features" else ()
    return [
        _reorder_dict(item, item_order) if isinstance(item, dict) else item
        for item in result
    ]


def _rounded(value: Any, key: str | None = None) -> Any:
    """``value`` with every float rounded to its key's served decimals
    (``_SERVED_DECIMALS``); a list's numbers take the list's key."""
    if isinstance(value, float):
        return round(value, _SERVED_DECIMALS.get(key or "", _DEFAULT_DECIMALS))
    if isinstance(value, dict):
        return {k: _rounded(v, k) for k, v in value.items()}
    if isinstance(value, list):
        return [_rounded(v, key) for v in value]
    return value


def _tag_seen(result: Any, seen: dict[str, int]) -> None:
    """Annotate dicts whose ``id`` is in ``seen`` with ``_seen_in_call``,
    the number of the reader's call that first returned it.

    Tags only rows (dicts carrying an ``id`` key): Find's rows and Inspect's
    answer, which is the row of the object it read.
    """
    if isinstance(result, dict):
        fid = result.get("id")
        if isinstance(fid, str) and fid in seen:
            result["_seen_in_call"] = seen[fid]
        for v in result.values():
            _tag_seen(v, seen)
    elif isinstance(result, list):
        for item in result:
            _tag_seen(item, seen)


def _collect_ids(result: Any, out: list[str]) -> None:
    """Walk a tool result and collect the ids of the rows it returns (every
    ``id``; a ``neighbor`` names an object, it returns no row of it). Feeds
    the seen-in-call registry.
    """
    if isinstance(result, dict):
        for k, v in result.items():
            if k == "id" and isinstance(v, str):
                out.append(v)
            else:
                _collect_ids(v, out)
    elif isinstance(result, list):
        for item in result:
            _collect_ids(item, out)


def _reorder_dict(d: dict[str, Any], order: tuple[str, ...]) -> dict[str, Any]:
    """Reorder a dict per ``order``; unknown keys keep insertion order at end.

    Preserves Python's dict insertion-order contract so the JSON serializer
    emits keys in the chosen order.
    """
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
