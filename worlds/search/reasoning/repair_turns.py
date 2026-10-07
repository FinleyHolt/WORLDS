"""The ``[Repair]`` turns a Reasoner is served (§III-C, Algorithm 1 lines 2–3 and 10).

When a reply misses its stage's wire protocol (an empty turn, a call
written as prose, text where a call was due, a repeated call, a tour plan
citing ungrounded ids, a malformed ``record_evidence``), the orchestrator
appends one deterministic ``[Repair]`` user turn naming what to fix. Every
such text is built here, grouped by site; the loop that spends each budget
names it.
"""

from __future__ import annotations

import json
import re
from typing import Sequence

#: The most fids one repair message lists.
_FID_LIST_CAP = 40


def _fid_list(fids: Sequence[str]) -> str:
    """A fid list capped at :data:`_FID_LIST_CAP`."""
    if not fids:
        return "(empty)"
    shown = ", ".join(fids[:_FID_LIST_CAP])
    return shown if len(fids) <= _FID_LIST_CAP else f"{shown} (and {len(fids) - _FID_LIST_CAP} more)"


def _grounded_text(fids: Sequence[str], *, lookup: bool = False) -> str:
    """The grounded fids, each once in order, then "or any id a lookup
    returns" when the site offers lookups."""
    grounded = list(dict.fromkeys(f for f in fids if f))
    if lookup:
        return f"{_fid_list(grounded)}, or any id a lookup returns" if grounded else "any id a lookup returns"
    return _fid_list(grounded)


def _shown_ids(grounded: list[str]) -> str:
    """The first eight grounded ids, with an ellipsis when there are more."""
    shown = ", ".join(grounded[:8])
    suffix = " ..." if len(grounded) > 8 else ""
    return f"{shown}{suffix}"


def _empty_turn(suggested: str, grounded_hint: str = "") -> str:
    """A turn with no text and no tool call (the ``<think>`` budget spent)."""
    body = (
        "Your last turn returned no committed output (no text and no "
        "tool_call). Most likely you spent the output budget inside "
        "<think> and ran out before emitting anything on the visible "
        "channel.\n\n"
        f"Cut the thinking short on this next turn. Commit now: "
        f"{suggested}."
    )
    if grounded_hint:
        body += f"\n\n{grounded_hint}"
    return body


def _missing_field(lines: list[str], grounded: str, suggested_action: str = "") -> str:
    """A reply missing a required field: each miss on its line, the ids it
    may cite, and the fallback when it cannot fill the field."""
    suffix = "\n\nGrounded fids you can reference: " + grounded if grounded else ""
    if suggested_action:
        suffix += (
            "\n\nIf you cannot fill the missing field cleanly, "
            f"{suggested_action} instead so the prior state stays in "
            "place."
        )
    body = "\n".join(f"  - {line}" for line in lines)
    return (
        "Your last reply is missing a required field. Fix the field(s) "
        "named below and re-emit the payload:\n"
        f"{body}{suffix}"
    )


# ---------------------------------------------------------------------------
# Ground: the tool loop until ``done_querying``
# ---------------------------------------------------------------------------

# The duplicate-dispatch repair, followed by one ``format_dup_event`` line
# per duplicate; ``{where}`` and ``{act}`` are Ground's or the stop round's.
_DUP_DISPATCH_EXPLANATION_HEAD = (
    "You re-issued tool call(s) you already executed {where} "
    "with identical arguments. The cached result is shown below; "
    "you already have this information. Read the cached result, "
    "act on what it tells you ({act}), or move to a "
    "different query (different feature_id, different concept, "
    "different anchor). Do not re-issue the same call.\n\n"
    "Duplicate calls and their cached results:\n"
)
_DUP_GROUND = {
    "where": "this stage",
    "act": (
        "call ``done_querying`` and commit the tour plan with the "
        "feature_id you found, or declare the binding unresolved if "
        "the result is empty"
    ),
}
_DUP_STOP = {"where": "at this stop", "act": "fire ``record_evidence`` or carry on"}


#: How much of a duplicate call's arguments and cached result its repair quotes.
_DUP_ARGS_CHARS = 200
_DUP_RESULT_CHARS = 400


def format_dup_event(
    *,
    name: str,
    args: dict,
    cached_result: str | None,
) -> str:
    """One duplicate call: its args and a preview of its cached result."""
    try:
        args_blob = json.dumps(args, sort_keys=True, default=str)
    except (TypeError, ValueError):
        args_blob = str(args)
    if len(args_blob) > _DUP_ARGS_CHARS:
        args_blob = args_blob[:_DUP_ARGS_CHARS] + "..."
    body = [f"  - {name}({args_blob})"]
    if cached_result is not None:
        preview = cached_result.strip()
        if len(preview) > _DUP_RESULT_CHARS:
            preview = preview[:_DUP_RESULT_CHARS] + "..."
        body.append(f"    cached result: {preview}")
    return "\n".join(body)


def duplicate_dispatch_repair(
    dup_details: list[str], *, terminal_tool_names: frozenset[str] = frozenset()
) -> str:
    """The duplicate-dispatch repair, quoting each cached result so the
    model sees the answer it already has. A turn whose terminal is
    ``record_evidence`` is the stop round's; any other is Ground's."""
    terms = _DUP_STOP if "record_evidence" in terminal_tool_names else _DUP_GROUND
    return _DUP_DISPATCH_EXPLANATION_HEAD.format(**terms) + "\n".join(dup_details)


def ground_nudge_repair(n_turns: int, grounded: list[str]) -> str:
    """The once-per-Reasoner reminder that ``done_querying`` exists, after
    ``n_turns`` tool turns without it."""
    grounded_line = ""
    if grounded:
        grounded_line = (
            f"\n\nFeature ids you have already grounded: "
            f"{_shown_ids(grounded)}."
        )
    return (
        f"You have taken {n_turns} tool turns "
        "this stage. If you have grounded every "
        "Stage-1 anchor (or established that an anchor "
        "is not in the tile), call ``done_querying`` "
        "now and the orchestrator will move you to "
        "the receipt commit. Each additional query "
        "costs latency for this reasoner without "
        "buying more grounding." + grounded_line
    )


def ground_empty_repair(grounded: list[str]) -> str:
    """Ground's empty turn, naming the ids already grounded."""
    grounded_hint = ""
    if grounded:
        grounded_hint = (
            f"Feature ids you have already grounded this run: "
            f"{_shown_ids(grounded)}."
        )
    return _empty_turn(
        "emit a real tool_call (search_features, "
        "get_feature_context) or ``done_querying`` "
        "if you have grounded everything you can",
        grounded_hint,
    )


# A ``name(`` token in visible text; matched against the offered tool names.
_PROSE_CALL_NAME_RE = re.compile(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s*\(")


def prose_call_hits(text: str, registered_tools: list[dict]) -> list[tuple[str, str]]:
    """Every offered tool ``text`` names as ``name(``, as ``(name, snippet)``
    with a short window of the prose around it for the repair to quote."""
    if not text:
        return []
    registered = {
        (t.get("function") or {}).get("name") or "" for t in registered_tools or []
    }
    registered.discard("")
    if not registered:
        return []
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for m in _PROSE_CALL_NAME_RE.finditer(text):
        name = m.group(1)
        if name not in registered or name in seen:
            continue
        seen.add(name)
        start = max(0, m.start() - 24)
        end = min(len(text), m.end() + 96)
        window = text[start:end].replace("\n", " ").strip()
        if start > 0:
            window = "..." + window
        if end < len(text):
            window = window + "..."
        out.append((name, window))
    return out


def ground_prose_repair(hits: list[tuple[str, str]]) -> str:
    """Tool calls described in prose (:func:`prose_call_hits`) that never
    reached the tool-call channel, each quoted back."""
    offenders = "\n".join(f"  - {name}: {snippet!r}" for name, snippet in hits)
    return (
        "Your post-</think> output described tool calls "
        "in prose without emitting them on the tool_call "
        "channel. The calls did not happen; the "
        "dispatcher only sees real tool_call envelopes "
        "(the OpenAI function-calling shape the chat "
        "completion API uses), not prose like 'I should "
        "call X(...)'. Re-emit each call now through "
        "the tool_call channel, with concrete arguments. "
        "If you no longer need the call, emit "
        f"``done_querying`` instead.\n\nOffenders:\n{offenders}"
    )


#: A text turn that names no tool: Ground expects a call.
GROUND_TEXT_TURN_REPAIR = (
    "Stage 2 expects a tool call. Emit a world-state "
    "query (search_features, get_feature_context) or "
    "``done_querying`` if you are finished."
)


# ---------------------------------------------------------------------------
# Ask: the tour-plan commit
# ---------------------------------------------------------------------------


def ask_grounding_repair(
    *,
    question_drops: list[dict],
    observation_drops: list[dict],
    candidate_drops: list[str],
    grounded_fids: set[str],
) -> str:
    """The repair for Ask's validator drops, or ``""`` when none applies:
    ungrounded ids are named against this Reasoner's grounded set (Ask
    offers no tool to find another), and missing fields are listed.
    """
    grounded_list = sorted(grounded_fids)
    offending: list[str] = list(candidate_drops)
    missing: list[str] = []
    for d in question_drops:
        reason = d.get("reason")
        leaf_id = str(d.get("id") or "")
        ref = d.get("referent_fid")
        if reason == "leaf_referent_fid_not_grounded" and isinstance(ref, str) and ref:
            offending.append(ref)
        elif reason == "leaf_missing_referent_fid":
            missing.append(f"leaf {leaf_id!r} is missing a ``referent_fid``")
    for d in observation_drops:
        reason = d.get("reason")
        tgt = d.get("target_fid")
        if reason == "target_fid_not_grounded" and isinstance(tgt, str) and tgt:
            offending.append(tgt)
        elif reason == "no_target_fid":
            missing.append("observation has no ``target_fid``")
    grounded_text = _grounded_text(grounded_list)
    if not offending:
        return _missing_field(missing, grounded_text if grounded_list else "") if missing else ""
    missing_text = "".join(f"\n  - {m}" for m in missing)
    return (
        "Your tour plan cites feature ids your Stage 2 calls did not "
        "return. Every ``feature_id``, ``referent_fid`` and "
        "``target_fid`` must be one of the ids below.\n\n"
        f"Grounded fids: {grounded_text}\n"
        f"Offending fids: {', '.join(dict.fromkeys(offending))}\n\n"
        "Drop the items that cite an id outside that list, or cite a "
        "listed id instead."
        + (
            " A binding left with no listed candidate moves to "
            "``unresolved_bindings`` with what you tried."
            if candidate_drops else ""
        )
        + (f" Also fill each missing field:{missing_text}\n" if missing else " ")
        + "Re-emit the full JSON object now."
    )


# ---------------------------------------------------------------------------
# The stop round: ``record_evidence``
# ---------------------------------------------------------------------------

def missing_leader_or_rationale_repair(
    *, has_rationale: bool, has_leader: bool, grounded: Sequence[str]
) -> str:
    """A ``record_evidence`` with no rationale or no leader object."""
    missing = [name for name, has in (("``rationale``", has_rationale),
                                      ("``leader`` object", has_leader)) if not has]
    return _missing_field(
        ["record_evidence has no " + " and no ".join(missing)],
        _grounded_text(grounded, lookup=True),
        "carry on with a short visible-channel acknowledgement",
    )


def leader_invalid_repair(*, drops: list[dict], grounded: Sequence[str]) -> str:
    """A ``record_evidence`` whose leader the parser rejected: an empty
    field is named as missing, else the leader's fid as ungrounded."""
    leader = next((d for d in drops if d.get("role") == "leader"), {})
    reason = leader.get("reason")
    grounded_text = _grounded_text(grounded, lookup=True)
    if reason in ("empty_target_fid", "empty_prose"):
        field_name = "target_fid" if reason == "empty_target_fid" else "prose_belief"
        return _missing_field(
            [f"record_evidence leader has an empty ``{field_name}``"], grounded_text
        )
    fid = leader.get("target_fid")
    return (
        "Your call referenced feature ids the world does not carry. The "
        "grounded set is every feature id the runtime graph can place: "
        "the map's features and every in-flight detection.\n\n"
        f"Grounded fids: {grounded_text}\n"
        f"Offending fids: {fid if isinstance(fid, str) and fid else '(none captured)'}\n\n"
        "Every referenced ``feature_id`` must be one of those. Drop the "
        "items that reference an id outside it, or find the id you meant "
        "with ``search_features``. Re-emit the full payload now."
    )


#: A stop-round turn with no text and no tool call.
STOP_EMPTY_REPAIR = _empty_turn(
    "fire ``record_evidence`` with your current best "
    "ranked candidates, call a graph tool, or commit "
    "a short visible-channel acknowledgement as carry "
    "on"
)


# ---------------------------------------------------------------------------
# The Examiner: graph tools until ``done_grading``
# ---------------------------------------------------------------------------

EXAMINER_EMPTY_REPAIR = _empty_turn(
    "emit a real tool call (search_features / "
    "get_feature_context) or "
    "``done_grading`` if you have enough "
    "evidence to commit the verdict"
)
EXAMINER_TEXT_TURN_REPAIR = (
    "Examiner expects a tool call. Emit a "
    "world-state query or ``done_grading`` when you "
    "have enough evidence."
)
