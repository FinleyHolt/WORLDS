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
  2. run it: the read-only calls concurrently, each answer then rendered
     (tagged, capped, serialised) one at a time in the model's call order,
     numbered by its place among every call the agent made, so which call
     finished first changes no byte; the terminals serially
     on the caller's thread (their callbacks mutate the caller's state);
  3. deliver each result in the order the model made the calls, adding
     every id Find returned, the id Inspect read and every id its answer
     surfaced to the stage's grounded set (:func:`grounded_by`).
"""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Protocol

from worlds.search.llm.tools import OPENAI_GRAPH_TOOLS, ToolContext
from worlds.search.llm.tools.dispatch import render_tool_answer, tool_answer
from worlds.search.reasoning.repair_turns import (
    GROUND_DUP_DISPATCH_POLICY,
    commit_repair,
    duplicate_dispatch_findings,
    format_dup_event,
)


def grounded_by(name: str, args: dict, result: object) -> list[str]:
    """The feature ids one call grounds: every id a Find returned; the id an
    Inspect read and every id its answer surfaced, each ``neighbor`` (its
    relations, proximity, related, across and frame rows) and the object its
    frame faces (none when it answered with an error); any other tool
    grounds nothing. ``result`` is the call's answer, the JSON string a
    graph tool returns or the raw value an ``extra_dispatch`` callable
    returns."""
    if isinstance(result, str):
        try:
            result = json.loads(result)
        except (json.JSONDecodeError, TypeError, ValueError):
            return []
    if name == "search_features" and isinstance(result, list):
        return [str(r["id"]) for r in result if isinstance(r, dict) and r.get("id")]
    if name == "get_feature_context":
        fid = args.get("feature_id")
        if not fid or (isinstance(result, dict) and "error" in result):
            return []
        surfaced = [str(fid)]
        _collect_neighbours(result, surfaced)
        frame = result.get("frame_meta") if isinstance(result, dict) else None
        if isinstance(frame, dict) and frame.get("facing_ref") and not str(
            frame.get("frame_basis") or ""
        ).startswith("cardinal:"):
            surfaced.append(str(frame["facing_ref"]))
        return surfaced
    return []


def _collect_neighbours(answer: object, out: list[str]) -> None:
    """Every ``neighbor`` id anywhere in an Inspect answer, in order."""
    if isinstance(answer, dict):
        for key, value in answer.items():
            if key == "neighbor" and isinstance(value, str) and value:
                out.append(value)
            else:
                _collect_neighbours(value, out)
    elif isinstance(answer, list):
        for item in answer:
            _collect_neighbours(item, out)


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

    Why local rather than reusing ``ToolContext.tool_result_cache``: that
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
    call_nos: dict[str, int],
) -> dict[str, object]:
    """Run every planned call: the read-only ones on up to eight threads
    (a batch of N lookups pays about one round trip), each graph answer
    rendered after all have run, in the model's call order, as the agent's
    ``call_nos[key]``-th call; then the
    terminals serially on this thread. A tool's ``ValueError`` /
    ``KeyError`` / ``TypeError`` / ``RuntimeError`` is its result, as
    ``{"error": ...}``."""

    def _error(e: Exception) -> dict:
        return {"error": f"{type(e).__name__}: {e}"}

    def _answer(name: str, args: dict) -> tuple[object, bool]:
        """The call's answer, and whether it is a graph answer to render."""
        try:
            if name in extra_dispatch:
                return extra_dispatch[name](args), False
            return tool_answer(ctx, name, args), True
        except (ValueError, KeyError, TypeError, RuntimeError) as e:
            return _error(e), False

    results_by_key: dict[str, object] = {}
    non_terminal_keys = [k for k, v in unique_tasks.items() if not v[2]]
    terminal_keys = [k for k, v in unique_tasks.items() if v[2]]

    if non_terminal_keys:
        max_workers = min(8, len(non_terminal_keys))
        with ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="dispatch-tool"
        ) as pool:
            futures = {
                k: pool.submit(_answer, unique_tasks[k][0], unique_tasks[k][1])
                for k in non_terminal_keys
            }
        for k in non_terminal_keys:
            name, args, _ = unique_tasks[k]
            answer, render = futures[k].result()
            try:
                results_by_key[k] = (
                    render_tool_answer(ctx, name, args, answer, call_no=call_nos[k])
                    if render
                    else answer
                )
            except (ValueError, KeyError, TypeError, RuntimeError) as e:
                results_by_key[k] = _error(e)

    for k in terminal_keys:
        name, args, _ = unique_tasks[k]
        results_by_key[k] = _answer(name, args)[0]
    return results_by_key


def dispatch_tool_calls(
    agent: DispatchTarget,
    tool_calls: list[dict],
    ctx: ToolContext,
    *,
    extra_dispatch: dict | None = None,
    grounded: set[str] | None = None,
    dispatch_history: DispatchHistory | None = None,
    terminal_tool_names: frozenset[str] = frozenset(),
) -> None:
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
    """
    batch = _plan_batch(
        tool_calls,
        dispatch_history=dispatch_history,
        terminal_tool_names=terminal_tool_names,
    )
    # Every call the agent made counts, a repeat and a terminal too, so a
    # ``_seen_in_call: n`` names the agent's own n-th call.
    first_call = ctx.dispatch_state["call"] + 1
    call_nos: dict[str, int] = {}
    for i, call in enumerate(batch.calls):
        if call.mode == "unique":
            call_nos[call.batch_key] = first_call + i
    ctx.dispatch_state["call"] += len(batch.calls)
    results_by_key = _run_batch(batch.unique_tasks, ctx, extra_dispatch or {}, call_nos)

    remembered_keys: set[str] = set()
    for call in batch.calls:
        name, args = call.name, call.args
        is_duplicate = call.mode == "cached"
        if is_duplicate:
            result: object = call.cached
        else:
            result = results_by_key[call.batch_key]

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

        if grounded is not None:
            grounded.update(grounded_by(name, args, result))
        agent.append_tool_result(call.tc.get("id") or "", name, result)

    if batch.duplicates:
        commit_repair(
            reasoner=agent,
            policy=GROUND_DUP_DISPATCH_POLICY,
            findings=duplicate_dispatch_findings(
                batch.dup_details, terminal_tool_names=terminal_tool_names
            ),
        )
