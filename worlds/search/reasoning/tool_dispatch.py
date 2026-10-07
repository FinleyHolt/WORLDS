"""Find and Inspect, dispatched for an agent's tool turn (§III-B "Agentic retrieval").

The agents reach the Structured World State only through two read-only
tools, ``search_features`` (Find) and ``get_feature_context`` (Inspect), and
conclude through a terminal tool (``done_querying`` in Ground,
``record_evidence`` at a stop, ``done_grading`` for the Examiner; Algorithm 1
lines 2, 9 and 10). :func:`dispatch_tool_calls` runs one turn's calls:

  1. plan: arguments are bent to the schema's types (:func:`coerce_tool_args`);
     a repeat of an earlier call this stage is answered from
     :class:`DispatchHistory` and named in one ``[Repair]`` turn; identical
     calls in one batch run once;
  2. run: read-only calls concurrently, then rendered in the model's call
     order, so which call finished first changes no byte; terminals
     serially on the caller's thread (their callbacks mutate its state);
  3. deliver each result in call order, adding the ids it grounds
     (:func:`grounded_by`) to the stage's grounded set.
"""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from worlds.search.llm.tools import OPENAI_GRAPH_TOOLS, ToolContext
from worlds.search.llm.tools.dispatch import render_tool_answer, tool_answer
from worlds.search.reasoning.chat_agent import ChatAgent
from worlds.search.reasoning.repair_turns import duplicate_dispatch_repair, format_dup_event


def grounded_by(name: str, args: dict, result: object) -> list[str]:
    """The feature ids one call grounds: every id a Find returned; for an
    Inspect without error, the id it read, every ``neighbor`` in its answer
    and the object its frame faces. Any other tool grounds nothing."""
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
    """SHA-1 over ``(name, sorted_args_json)``, so key order never makes two
    identical calls differ."""
    try:
        args_blob = json.dumps(args, sort_keys=True, default=str)
    except (TypeError, ValueError):
        args_blob = repr(sorted((args or {}).items()))
    return hashlib.sha1(f"{name}\0{args_blob}".encode("utf-8")).hexdigest()


@dataclass
class DispatchHistory:
    """Per-stage, per-Reasoner record of dispatched calls by :func:`call_key`.

    A repeat replays the stored result and draws a ``[Repair]`` turn.
    ``ToolContext.tool_result_cache`` cannot serve here: it does not tell
    the caller a hit was a duplicate.
    """

    seen: dict[str, str] = field(default_factory=dict)

    def lookup(self, name: str, args: dict) -> str | None:
        """The stored result for this call, or ``None`` on a first sighting."""
        return self.seen.get(call_key(name, args))

    def remember(self, name: str, args: dict, result: object) -> None:
        """Store ``result`` (JSON-serialised) under this call's key."""
        if isinstance(result, str):
            payload = result
        else:
            try:
                payload = json.dumps(result, default=str)
            except (TypeError, ValueError):
                payload = str(result)
        self.seen[call_key(name, args)] = payload


_TOOL_PARAMS: dict[str, dict] = {
    t["function"]["name"]: (t["function"].get("parameters") or {}).get("properties") or {}
    for t in OPENAI_GRAPH_TOOLS
    if isinstance(t, dict) and t.get("function")
}


def coerce_tool_args(name: str, args: object) -> dict:
    """Bend a tool call's arguments to the schema's declared types.

    ``tool_choice="auto"`` engages no grammar, so a model may send
    ``include_relations: true`` for a list, or ``"50"`` for a number. A bare
    ``true`` on an enum-typed array means every member, ``false`` or
    ``null`` none, a scalar a one-item list, a numeric string its number.
    Anything else passes through untouched.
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


@dataclass
class _Call:
    """One planned call. ``mode``: ``"cached"`` (an earlier turn's repeat),
    ``"unique"`` (run) or ``"intra_dup"`` (answered with its first's result).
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
    """Run every planned call: read-only ones on up to eight threads, each
    graph answer rendered afterwards in call order as the agent's
    ``call_nos[key]``-th call; then the terminals serially. A tool's
    ``ValueError`` / ``KeyError`` / ``TypeError`` / ``RuntimeError`` becomes
    its ``{"error": ...}`` result."""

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
    agent: ChatAgent,
    tool_calls: list[dict],
    ctx: ToolContext,
    *,
    extra_dispatch: dict | None = None,
    grounded: set[str] | None = None,
    dispatch_history: DispatchHistory | None = None,
    terminal_tool_names: frozenset[str] = frozenset(),
) -> None:
    """Dispatch one turn's tool calls and append their results in order
    (see the module docstring). ``extra_dispatch`` maps the tools outside
    the graph registry to callables taking ``args``.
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
        agent.append_repair(
            duplicate_dispatch_repair(batch.dup_details, terminal_tool_names=terminal_tool_names)
        )
