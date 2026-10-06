"""Find and Inspect, dispatched for an agent's tool turn (§III-B "Agentic retrieval").

The Reasoners reach the Structured World State only through two read-only
tools, ``search_features`` (Find) and ``get_feature_context`` (Inspect),
and record their conclusions through a terminal tool (``done_querying`` in
Ground, ``record_evidence`` at a stop); the Examiner uses the same two tools
and ``done_grading`` (Algorithm 1 lines 2, 9 and 10). One tool turn's calls
run through :func:`dispatch_tool_calls`:

  1. plan the batch: each call's arguments are bent to the schema's types
     (:func:`coerce_tool_args`); a call the Reasoner already made this stage
     is answered from its cache (:class:`DispatchHistory`) and named in one
     ``[Repair]`` turn; identical calls in one batch run once;
  2. run it: the read-only calls concurrently, the terminals serially on
     the caller's thread (their callbacks mutate the caller's state);
  3. deliver each result in the order the model made the calls, with a
     "did you mean" list on an empty Find whose query names no feature,
     folding Find and Inspect into the stage's :class:`GroundToolHistory`.
"""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Protocol

from worlds.search.llm.tools import OPENAI_GRAPH_TOOLS, ToolContext, dispatch_tool
from worlds.search.reasoning.repair_turns import (
    GROUND_DUP_DISPATCH_POLICY,
    commit_repair,
    duplicate_dispatch_findings,
    format_dup_event,
)


@dataclass
class GroundToolHistory:
    """Cumulative ground-truth record of an agent's Find and Inspect calls.

    Populated by :func:`dispatch_tool_calls`. Its
    :meth:`grounded_feature_ids` is the grounded set Ask's validators and the
    stop round's candidate parser hold every cited id to; the rest (search
    args, returned ids, feature metadata) lets a reader attribute a binding
    to the call that surfaced it.
    """

    searches: list[dict] = field(default_factory=list)
    feature_lookups: dict[str, set[str]] = field(default_factory=dict)
    feature_lookup_meta: dict[str, dict] = field(default_factory=dict)

    def record(self, name: str, args: dict, result: object) -> None:
        """Fold one tool call into the record: ``search_features`` and
        ``get_feature_context``; other tool names are ignored."""
        # ``dispatch_tool`` serialises cacheable-tool results to a JSON
        # string before returning (so cache hits and live calls are
        # byte-identical). Decode here so the per-tool branches can
        # introspect lists/dicts. ``extra_dispatch`` callables
        # return raw dicts that pass through unchanged.
        if isinstance(result, str):
            try:
                result = json.loads(result)
            except (json.JSONDecodeError, TypeError, ValueError):
                return
        if name == "search_features":
            self._record_search(args, result)
        elif name == "get_feature_context":
            self._record_lookup(args, result)

    def _record_search(self, args: dict, result: object) -> None:
        """A Find: the query args, the returned ids, and the name and
        category of the first eight."""
        ids: list[str] = []
        id_to_meta: dict[str, dict] = {}
        if isinstance(result, list):
            for r in result:
                if isinstance(r, dict) and r.get("id"):
                    rid = str(r["id"])
                    ids.append(rid)
                    id_to_meta[rid] = {
                        "name": r.get("name"),
                        "category": r.get("category"),
                    }
                    # First 8 entries get fuller metadata; the rest
                    # are id-only so the rendered block stays bounded.
                    if len(id_to_meta) >= 8:
                        break
        self.searches.append(
            {
                "query": args.get("query"),
                "category": args.get("category"),
                "anchor_feature_id": args.get("anchor_feature_id"),
                "relation": args.get("relation"),
                "direction": args.get("direction"),
                "returned_ids": ids,
                "id_to_meta": id_to_meta,
            }
        )

    def _record_lookup(self, args: dict, result: object) -> None:
        """An Inspect: which relation buckets were asked for, and the
        feature's name, category and a short neighbour preview."""
        fid = args.get("feature_id")
        if not fid:
            return
        relations: set[str] = set()
        for r in args.get("include_relations") or []:
            if isinstance(r, str) and r:
                relations.add(r)
        if args.get("related_to"):
            relations.add("related_to")
        if args.get("within_m") is not None or args.get("within_top_k") is not None:
            relations.add("proximity")
        if args.get("include_short_side_neighbors"):
            relations.add("short_side_neighbors")
        if not relations:
            relations.add("canonical")
        self.feature_lookups.setdefault(str(fid), set()).update(relations)
        ctx_meta = self.feature_lookup_meta.setdefault(str(fid), {})
        if not isinstance(result, dict):
            return
        if "name" not in ctx_meta and result.get("name"):
            ctx_meta["name"] = result["name"]
        if "category" not in ctx_meta and result.get("category"):
            ctx_meta["category"] = result["category"]
        neighbours_preview: list[str] = []
        for bucket_key in (
            "neighbors",
            "adjacent",
            "contains",
            "overlaps",
            "proximity",
            "short_side_neighbors",
        ):
            bucket = result.get(bucket_key)
            if isinstance(bucket, list):
                for entry in bucket[:3]:
                    if isinstance(entry, dict):
                        eid = entry.get("id") or entry.get("feature_id")
                        ename = entry.get("name") or entry.get("category")
                        if eid:
                            neighbours_preview.append(
                                f"{bucket_key}:{eid}"
                                + (f"({ename})" if ename else "")
                            )
                    elif isinstance(entry, str):
                        neighbours_preview.append(f"{bucket_key}:{entry}")
                    if len(neighbours_preview) >= 6:
                        break
            if len(neighbours_preview) >= 6:
                break
        if neighbours_preview:
            ctx_meta.setdefault("neighbours", neighbours_preview)

    def grounded_feature_ids(self) -> list[str]:
        """Feature ids the agent has read context for or surfaced via search."""
        ids: set[str] = set(self.feature_lookups.keys())
        for s in self.searches:
            for fid in s.get("returned_ids") or []:
                ids.add(fid)
        return sorted(ids)


def _did_you_mean_features(
    ctx: ToolContext,
    query: str,
    *,
    top_k: int = 3,
    min_ratio: float = 0.4,
) -> list[dict]:
    """Top-k closest feature names to ``query`` by sequence similarity.

    Used to attach a "did you mean" hint to an empty ``search_features``
    result so the model can self-correct on the spot when its own
    Interpret plan carried an OCR-corrupted or typo'd anchor name (e.g.
    "bluc retangleound" -> "blue rectangle ground"). Walks the entire
    per-tile feature index, scores each named feature with
    ``difflib.SequenceMatcher``, and returns the highest-scoring few.
    Open-vocabulary by construction: no token list, no synonym
    dictionary, no class filter.
    """
    import difflib

    q = (query or "").strip().lower()
    if not q:
        return []
    feature_index: dict = getattr(ctx, "_feature_index", {}) or {}
    scored: list[tuple[float, str, str, str]] = []
    for fid, info in feature_index.items():
        if not isinstance(info, dict):
            continue
        feat = info.get("feature") or {}
        name = (feat.get("name") if isinstance(feat, dict) else None) or ""
        name = name.strip()
        if not name:
            continue
        ratio = difflib.SequenceMatcher(None, q, name.lower()).ratio()
        if ratio >= min_ratio:
            scored.append((ratio, fid, info.get("category") or "?", name))
    scored.sort(reverse=True)
    return [
        {"id": fid, "category": cat, "name": name, "similarity": round(r, 2)}
        for r, fid, cat, name in scored[:top_k]
    ]


def _with_did_you_mean(ctx: ToolContext, args: dict, result: object) -> object:
    """An empty Find result, replaced by a diagnostic naming the closest
    feature names when the query (at least four characters) is close to
    any; any other result unchanged."""
    if not (isinstance(result, list) and len(result) == 0):
        return result
    query_text = str(args.get("query") or "").strip()
    if len(query_text) < 4:
        return result
    hints = _did_you_mean_features(ctx, query_text)
    if not hints:
        return result
    return {
        "matches": [],
        "no_matches": True,
        "query": query_text,
        "diagnostic": (
            f"search_features returned no matches for "
            f"query={query_text!r}. The closest feature "
            "names in this tile by character similarity "
            "are listed under did_you_mean. If your "
            "query was a typo or corrupted spelling, "
            "re-search using the canonical name. If "
            "none of these are right, declare the "
            "anchor unresolved in "
            "submit_resolution_receipt."
        ),
        "did_you_mean": hints,
    }


def call_key(name: str, args: dict) -> str:
    """SHA-1 over ``(name, sorted_args_json)``: argument key-order never
    makes two identical calls look different. The key both the in-batch
    coalescing and the cross-turn :class:`DispatchHistory` use."""
    try:
        args_blob = json.dumps(args, sort_keys=True, default=str)
    except (TypeError, ValueError):
        args_blob = repr(sorted((args or {}).items()))
    return hashlib.sha1(f"{name}\0{args_blob}".encode("utf-8")).hexdigest()


@dataclass
class DispatchHistory:
    """Per-stage, per-reasoner cache of dispatched tool calls.

    Keys each call by :func:`call_key`. On a repeat call the cached
    JSON-serialised result is replayed and a repair message is appended
    to the reasoner's transcript; the underlying tool is not re-run.

    Why local rather than reusing ``ToolContext.cache``: the upstream
    cache exists so live calls and replays produce byte-identical
    payloads; it does not signal "this is a duplicate" back to the
    caller. We need that signal here so the repair-round counter and
    the reasoner-side repair message fire only on duplicates, not on
    every cached hit (cached hits across retry rounds are normal
    when arg order shifts).
    """

    seen: dict[str, str] = field(default_factory=dict)

    def lookup(self, name: str, args: dict) -> str | None:
        """Return the cached result payload for this call, or ``None`` on
        a first sighting."""
        return self.seen.get(call_key(name, args))

    def remember(self, name: str, args: dict, result: object) -> None:
        """Cache ``result`` (JSON-serialised) under this call's key so a
        later identical call is flagged as a duplicate dispatch."""
        if isinstance(result, str):
            payload = result
        else:
            try:
                payload = json.dumps(result, default=str)
            except (TypeError, ValueError):
                payload = str(result)
        self.seen[call_key(name, args)] = payload


class DispatchTarget(Protocol):
    """What the dispatcher reads off an agent: a Reasoner or the Examiner
    (both ``chat_agent.ChatAgent``), or a test's stand-in."""

    def append_tool_result(
        self, tool_call_id: str, name: str, result: Any
    ) -> None:
        """Append a tool result turn keyed to ``tool_call_id``."""
        ...

    def append_repair(self, message: str) -> None:
        """Append a ``[Repair]`` correction turn to the transcript."""
        ...


_TOOL_PARAMS: dict[str, dict] = {
    t["function"]["name"]: (t["function"].get("parameters") or {}).get("properties") or {}
    for t in OPENAI_GRAPH_TOOLS
    if isinstance(t, dict) and t.get("function")
}


def coerce_tool_args(name: str, args: object) -> dict:
    """Bend a tool call's arguments to the schema's declared types.

    ``tool_choice="auto"`` engages no grammar, so a model may send
    ``include_relations: true`` where the contract says a list of relation
    names, or ``"50"`` where it says a number. Inkling did the first on 4 of
    24 episodes and every such call raised inside the recorder, which cost
    the whole Reasoner its Ground and its Ask. The schema says what was meant: a
    bare ``true`` on an enum-typed array means every member, ``false`` or
    ``null`` means none, a scalar means a one-item list, and a numeric
    string means its number. Anything the schema does not describe passes
    through untouched, and so does an argument that already fits.
    """
    if not isinstance(args, dict):
        return {}
    props = _TOOL_PARAMS.get(name) or {}
    out = dict(args)
    for key, spec in props.items():
        if key not in out or not isinstance(spec, dict):
            continue
        v = out[key]
        t = spec.get("type")
        if t == "array":
            if isinstance(v, bool):
                enum = (spec.get("items") or {}).get("enum") if isinstance(spec.get("items"), dict) else None
                out[key] = list(enum) if (v and enum) else []
            elif v is None:
                out[key] = []
            elif isinstance(v, (str, int, float)):
                out[key] = [v]
            elif isinstance(v, dict):
                out[key] = list(v.values())
        elif t == "boolean" and isinstance(v, str):
            low = v.strip().lower()
            if low in ("true", "yes", "1"):
                out[key] = True
            elif low in ("false", "no", "0", ""):
                out[key] = False
        elif t in ("number", "integer") and isinstance(v, str):
            try:
                out[key] = int(v) if t == "integer" else float(v)
            except ValueError:
                pass
    return out


# ---------------------------------------------------------------------------
# The dispatcher
# ---------------------------------------------------------------------------


@dataclass
class _Call:
    """One tool call of the batch, as planned.

    ``mode`` is ``"cached"`` (a repeat of an earlier turn's call, answered
    from :class:`DispatchHistory` with ``cached``), ``"unique"`` (the
    first of its ``batch_key`` in this batch, run) or ``"intra_dup"`` (a
    repeat within this batch, answered with its first's result).
    """

    tc: dict
    name: str
    args: dict
    mode: str
    batch_key: str = ""
    cached: str | None = None


@dataclass
class _Batch:
    """A planned batch: the calls in the model's order, the calls to run
    (``batch_key -> (name, args, is_terminal)``), and the cross-turn
    duplicates (how many distinct tool names, and one line each)."""

    calls: list[_Call] = field(default_factory=list)
    unique_tasks: dict[str, tuple[str, dict, bool]] = field(default_factory=dict)
    duplicates: int = 0
    dup_details: list[str] = field(default_factory=list)


def _plan_batch(
    tool_calls: list[dict],
    *,
    dispatch_history: DispatchHistory | None,
    terminal_tool_names: frozenset[str],
) -> _Batch:
    """Parse and coerce each call's arguments, answer the cross-turn
    repeats from the cache, and coalesce the in-batch repeats. A terminal
    or a nameless call is never coalesced: each gets a key of its own."""
    batch = _Batch()
    names_seen_duplicated: set[str] = set()
    intra_seen: set[str] = set()
    for tc in tool_calls:
        fn = tc.get("function") or {}
        name = fn.get("name") or ""
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except json.JSONDecodeError:
            args = {}
        args = coerce_tool_args(name, args)
        is_terminal = bool(name) and name in terminal_tool_names

        cached: str | None = None
        if dispatch_history is not None and name and not is_terminal:
            cached = dispatch_history.lookup(name, args)
        if cached is not None:
            batch.dup_details.append(
                format_dup_event(name=name, args=args, cached_result=cached)
            )
            if name not in names_seen_duplicated:
                names_seen_duplicated.add(name)
                batch.duplicates += 1
            batch.calls.append(_Call(tc, name, args, "cached", cached=cached))
            continue

        if name and not is_terminal:
            batch_key = call_key(name, args)
            if batch_key in intra_seen:
                batch.calls.append(_Call(tc, name, args, "intra_dup", batch_key))
                continue
            intra_seen.add(batch_key)
        else:
            batch_key = f"tc_{id(tc)}"

        batch.unique_tasks[batch_key] = (name, args, is_terminal)
        batch.calls.append(_Call(tc, name, args, "unique", batch_key))
    return batch


def _run_batch(
    unique_tasks: dict[str, tuple[str, dict, bool]],
    ctx: ToolContext,
    extra_dispatch: dict,
) -> dict[str, object]:
    """Run every planned call: the read-only ones on up to eight threads
    (a batch of N lookups pays about one round trip), then the terminals
    serially on this thread. A tool's ``ValueError`` / ``KeyError`` /
    ``TypeError`` / ``RuntimeError`` is its result, as ``{"error": ...}``."""

    def _run_one(name: str, args: dict) -> object:
        try:
            if name in extra_dispatch:
                return extra_dispatch[name](args)
            return dispatch_tool(ctx, name, args)
        except (ValueError, KeyError, TypeError, RuntimeError) as e:
            return {"error": f"{type(e).__name__}: {e}"}

    results_by_key: dict[str, object] = {}
    non_terminal_keys = [k for k, v in unique_tasks.items() if not v[2]]
    terminal_keys = [k for k, v in unique_tasks.items() if v[2]]

    if non_terminal_keys:
        max_workers = min(8, len(non_terminal_keys))
        with ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="dispatch-tool"
        ) as pool:
            future_to_key = {
                pool.submit(_run_one, unique_tasks[k][0], unique_tasks[k][1]): k
                for k in non_terminal_keys
            }
            for fut in as_completed(future_to_key):
                results_by_key[future_to_key[fut]] = fut.result()

    for k in terminal_keys:
        name, args, _ = unique_tasks[k]
        results_by_key[k] = _run_one(name, args)
    return results_by_key


def dispatch_tool_calls(
    agent: DispatchTarget,
    tool_calls: list[dict],
    ctx: ToolContext,
    *,
    extra_dispatch: dict | None = None,
    history: GroundToolHistory | None = None,
    dispatch_history: DispatchHistory | None = None,
    terminal_tool_names: frozenset[str] = frozenset(),
) -> tuple[list[dict], int]:
    """Dispatch one turn's tool calls and append their results in order.

    Read-only tools (Find and Inspect) fan out across threads; terminal
    tools (anything in ``terminal_tool_names``) run serially on the
    caller's thread because their ``extra_dispatch`` callbacks mutate
    closure-captured state and are not thread-safe. ``extra_dispatch`` is a
    name -> callable map for the tools outside the graph registry (each
    callable takes ``(args)`` and returns a JSON-serialisable result).

    Intra-batch deduplication: when the same ``(name, args)`` appears
    twice in one batch (excluding terminals), the underlying tool runs
    once and both ``tool_call_id``s receive the same result. Cross-turn
    deduplication via ``dispatch_history``: a key already in the history
    short-circuits to the cached payload and contributes one entry to the
    one ``[Repair]`` turn appended after the results, however many times
    it appears in this batch.

    Returns ``(events, n_duplicates)``; ``events`` follows input order.
    """
    batch = _plan_batch(
        tool_calls,
        dispatch_history=dispatch_history,
        terminal_tool_names=terminal_tool_names,
    )
    results_by_key = _run_batch(batch.unique_tasks, ctx, extra_dispatch or {})

    events: list[dict] = []
    remembered_keys: set[str] = set()
    for call in batch.calls:
        name, args = call.name, call.args
        is_duplicate = call.mode == "cached"
        if is_duplicate:
            result: object = call.cached
        else:
            result = results_by_key[call.batch_key]
            if name == "search_features":
                # A later intra-batch repeat of the call reads the same
                # diagnostic, so it is written back under the batch key.
                result = _with_did_you_mean(ctx, args, result)
                results_by_key[call.batch_key] = result

        is_terminal = bool(name) and name in terminal_tool_names
        if (
            dispatch_history is not None
            and call.mode == "unique"
            and name
            and not is_terminal
            and call.batch_key not in remembered_keys
        ):
            dispatch_history.remember(name, args, result)
            remembered_keys.add(call.batch_key)

        if history is not None:
            history.record(name, args, result)
        agent.append_tool_result(call.tc.get("id") or "", name, result)
        events.append(
            {
                "tool": name,
                "args": args,
                "result_kind": type(result).__name__,
                "duplicate": is_duplicate,
            }
        )

    if batch.duplicates:
        commit_repair(
            reasoner=agent,
            policy=GROUND_DUP_DISPATCH_POLICY,
            findings=duplicate_dispatch_findings(batch.dup_details),
        )
    return events, batch.duplicates
