"""The ``[Repair]`` turns a Reasoner is served (§III-C, Algorithm 1 lines 2–3 and 10).

A Reasoner's reply can miss the wire protocol its stage asks for: an empty
turn (the output budget spent inside ``<think>``), a tool call written as
prose, text where a tool call was due, a call it already made, a tour plan
whose questions or observations name objects it never grounded, or a
``record_evidence`` with no leader, no rationale or an ungrounded leader. The
orchestrator answers each with one deterministic ``[Repair]`` user turn
naming what to fix, rendered by ``repair.render_repair_message`` from the
findings built here. Every text the model reads in such a turn is in this
module or in ``repair.py``'s templates.

The sites, each a :class:`~worlds.search.reasoning.repair.RepairPolicy`:

  - Ground: an empty turn, a prose call, a text turn, a duplicate call,
    and the nudge toward ``done_querying`` after ``GROUND_NUDGE_AT_TURN``
    tool turns.
  - Ask: a tour plan that grounds no question or no observation,
    re-asked with the offending ids named.
  - The stop round: a demoted ``record_evidence`` (revoked from the
    history before the repair), an empty turn, and a duplicate call.
  - The Examiner's grading: an empty turn and a text turn.

A policy's ``template`` picks the renderer; the loop that spends each
budget names it (``MAX_GROUND_TOOL_TURNS``, ``MAX_ASK_GROUNDING_REPAIR``,
``MAX_ROUND_EMPTY``, ``MAX_EXAMINER_TOOL_TURNS``).
"""

from __future__ import annotations

import json
import re
from typing import Protocol

from worlds.search.reasoning.repair import (
    RepairFinding,
    RepairPolicy,
    render_repair_message,
)


class RepairTarget(Protocol):
    """An agent a ``[Repair]`` turn is appended to."""

    def append_repair(self, message: str) -> None:
        """Append a ``[Repair]`` correction turn to the transcript."""
        ...


def commit_repair(
    *,
    reasoner: RepairTarget,
    policy: RepairPolicy,
    findings: list[RepairFinding],
) -> None:
    """Render ``findings`` under ``policy`` and append the turn."""
    reasoner.append_repair(render_repair_message(policy=policy, findings=findings))


def _shown_ids(grounded: list[str]) -> str:
    """The first eight grounded ids, with an ellipsis when there are more."""
    shown = ", ".join(grounded[:8])
    suffix = " ..." if len(grounded) > 8 else ""
    return f"{shown}{suffix}"


# ---------------------------------------------------------------------------
# Ground: the tool loop until ``done_querying``
# ---------------------------------------------------------------------------

# The tool loop owns the turn budget (``MAX_GROUND_TOOL_TURNS``); each
# miss gets one repair turn and the next iteration carries it forward.
GROUND_DUP_DISPATCH_POLICY = RepairPolicy(template="protocol-shape")
GROUND_NUDGE_POLICY = RepairPolicy(template="protocol-shape")
GROUND_EMPTY_POLICY = RepairPolicy(template="empty-turn")
GROUND_PROSE_POLICY = RepairPolicy(template="protocol-shape")
GROUND_INVALID_TOOL_POLICY = RepairPolicy(template="protocol-shape")

# The duplicate-dispatch explanation, rendered verbatim into the
# ``protocol-shape`` template; each duplicate's ``format_dup_event`` line
# follows it. ``{where}`` and ``{act}`` name the site's own terms: Ground's
# ``done_querying``, or the stop round's ``record_evidence`` and carry-on.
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
    """Render one duplicate-dispatch event for the [Repair] message.

    The model failed to recognise it had already executed this exact
    call. Quoting the args and a preview of the cached result inline
    forces the model to see the answer it already has, instead of
    re-issuing the same query.
    """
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


def duplicate_dispatch_findings(
    dup_details: list[str], *, terminal_tool_names: frozenset[str] = frozenset()
) -> list[RepairFinding]:
    """The duplicate-dispatch finding: the offending calls and the cached
    results quoted inline, so the model sees the answer it already has (a
    generic "vary the call" drew byte-identical re-issues). A turn whose
    terminal is ``record_evidence`` is the stop round's, and the finding
    names that round's two answers; any other is Ground's."""
    body = "\n".join(dup_details) if dup_details else ""
    terms = _DUP_STOP if "record_evidence" in terminal_tool_names else _DUP_GROUND
    return [
        RepairFinding(
            kind="duplicate_dispatch",
            explanation=_DUP_DISPATCH_EXPLANATION_HEAD.format(**terms) + body,
        )
    ]


def ground_nudge_findings(n_turns: int, grounded: list[str]) -> list[RepairFinding]:
    """The once-per-Reasoner reminder that ``done_querying`` exists, after
    ``n_turns`` tool turns without it."""
    grounded_line = ""
    if grounded:
        grounded_line = (
            f"\n\nFeature ids you have already grounded: "
            f"{_shown_ids(grounded)}."
        )
    return [
        RepairFinding(
            kind="ground_nudge",
            explanation=(
                f"You have taken {n_turns} tool turns "
                "this stage. If you have grounded every "
                "Stage-1 anchor (or established that an anchor "
                "is not in the tile), call ``done_querying`` "
                "now and the orchestrator will move you to "
                "the receipt commit. Each additional query "
                "costs latency for this reasoner without "
                "buying more grounding." + grounded_line
            ),
        )
    ]


def ground_empty_findings(grounded: list[str]) -> list[RepairFinding]:
    """A turn with no text and no tool call: almost always the model burning
    its ``<think>`` budget."""
    grounded_hint = ""
    if grounded:
        grounded_hint = (
            f"Feature ids you have already grounded this run: "
            f"{_shown_ids(grounded)}."
        )
    return [
        RepairFinding(
            kind="empty_turn",
            context={
                "suggested_next_action": (
                    "emit a real tool_call (search_features, "
                    "get_feature_context) or ``done_querying`` "
                    "if you have grounded everything you can"
                ),
                "grounded_hint": grounded_hint,
            },
        )
    ]


# Prose-style call detection: a function-name token followed by an
# opening paren in the assistant's post-</think> content, when the model
# was supposed to emit a real tool call instead. Tool names are
# extracted from the live tool list at the call site so this stays
# open-vocabulary; the regex just enforces the ``name(`` shape.
_PROSE_CALL_NAME_RE = re.compile(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s*\(")


def prose_call_hits(text: str, registered_tools: list[dict]) -> list[tuple[str, str]]:
    """Every offered tool ``text`` names as ``name(``, with a quoted snippet.

    Each tuple is ``(name, snippet)`` where ``snippet`` is a short window
    of the prose around the offending ``name(...)`` substring (including
    a few characters before and the parenthesised tail, capped). The
    snippet is what the [Repair] message quotes back to the model so the
    model knows exactly which sentence it wrote that did not commit the
    call.
    """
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


def ground_prose_findings(hits: list[tuple[str, str]]) -> list[RepairFinding]:
    """Tool calls described in prose (:func:`prose_call_hits`) that never
    reached the tool-call channel."""
    return [
        RepairFinding(
            kind="prose_call_hit",
            offender_id=name,
            offender_value=snippet,
            explanation=(
                "Your post-</think> output described tool calls "
                "in prose without emitting them on the tool_call "
                "channel. The calls did not happen; the "
                "dispatcher only sees real tool_call envelopes "
                "(the OpenAI function-calling shape the chat "
                "completion API uses), not prose like 'I should "
                "call X(...)'. Re-emit each call now through "
                "the tool_call channel, with concrete arguments. "
                "If you no longer need the call, emit "
                "``done_querying`` instead."
            ),
        )
        for name, snippet in hits
    ]


#: A text turn that names no tool: Ground expects a call.
GROUND_TEXT_TURN_FINDINGS = [
    RepairFinding(
        kind="invalid_tool_name",
        explanation=(
            "Stage 2 expects a tool call. Emit a world-state "
            "query (search_features, get_feature_context) or "
            "``done_querying`` if you are finished."
        ),
    )
]


# ---------------------------------------------------------------------------
# Ask: the tour-plan commit
# ---------------------------------------------------------------------------

# A tour plan that grounds nothing is repaired at most
# ``ask.MAX_ASK_GROUNDING_REPAIR`` times before the Reasoner is dropped.
ASK_GROUNDING_POLICY = RepairPolicy(template="by-finding")


def ask_grounding_findings(
    *,
    question_drops: list[dict],
    observation_drops: list[dict],
    candidate_drops: list[str],
    grounded_fids: set[str],
) -> list[RepairFinding]:
    """Build :class:`RepairFinding` list from Ask validator drops.

    Covers five predicate classes:

      - ``candidate_fid_not_grounded``: a binding candidate's
        ``feature_id`` was not in the grounded set.

      - ``leaf_referent_fid_not_grounded``: leaf's ``referent_fid`` was
        a string but not in the grounded set.
      - ``target_fid_not_grounded``: observation's ``target_fid`` was a
        string but not in the grounded set.
      - ``leaf_missing_referent_fid``: leaf carried no
        ``referent_fid`` at all.
      - ``observation_target_unset``: observation submitted with no
        ``target_fid`` (the synthesizer cannot place such a stop).
    """
    findings: list[RepairFinding] = []
    grounded_list = sorted(grounded_fids)
    for fid in candidate_drops:
        findings.append(
            RepairFinding(
                kind="candidate_fid_not_grounded",
                offender_value=fid,
                explanation=f"binding candidate feature_id={fid!r} is not in the grounded set",
                context={"grounded": grounded_list},
            )
        )
    for d in question_drops:
        reason = d.get("reason")
        leaf_id = str(d.get("id") or "")
        if reason == "leaf_referent_fid_not_grounded":
            ref = d.get("referent_fid")
            if isinstance(ref, str) and ref:
                findings.append(
                    RepairFinding(
                        kind="leaf_referent_fid_not_grounded",
                        offender_id=leaf_id,
                        offender_value=ref,
                        explanation=(
                            f"leaf {leaf_id!r} referent_fid={ref!r} is not "
                            "in the grounded set"
                        ),
                        context={"grounded": grounded_list},
                    )
                )
        elif reason == "leaf_missing_referent_fid":
            findings.append(
                RepairFinding(
                    kind="leaf_missing_referent_fid",
                    offender_id=leaf_id,
                    offender_value="",
                    explanation=(f"leaf {leaf_id!r} is missing a ``referent_fid``"),
                    context={"grounded": grounded_list},
                )
            )
    for d in observation_drops:
        reason = d.get("reason")
        if reason == "target_fid_not_grounded":
            tgt = d.get("target_fid")
            if isinstance(tgt, str) and tgt:
                findings.append(
                    RepairFinding(
                        kind="target_fid_not_grounded",
                        offender_id="",
                        offender_value=tgt,
                        explanation=(
                            f"observation target_fid={tgt!r} is not in the grounded set"
                        ),
                        context={"grounded": grounded_list},
                    )
                )
        elif reason == "no_target_fid":
            findings.append(
                RepairFinding(
                    kind="observation_target_unset",
                    offender_id="",
                    offender_value="",
                    explanation="observation has no ``target_fid``",
                    context={"grounded": grounded_list},
                )
            )
    return findings


# ---------------------------------------------------------------------------
# The stop round: ``record_evidence``
# ---------------------------------------------------------------------------

# Per-stop record_evidence demotion. The stop round's tool-turn budget
# (``max_tool_turns``) owns the retries; each demotion is one repair.
STOP_RECORD_EVIDENCE_POLICY = RepairPolicy(template="by-finding")
# An empty stop-round turn is repaired; ``stop_round.MAX_ROUND_EMPTY``
# empty turns in a row end the round.
STOP_EMPTY_POLICY = RepairPolicy(template="empty-turn")


class _Revocable(RepairTarget, Protocol):
    def revoke_last_tool_call(self, tool_call_id: str) -> bool:
        """Drop a dispatched call and its result from the history."""
        ...


def commit_record_evidence_repair(
    *,
    reasoner: _Revocable,
    revoked_id: str,
    findings: list[RepairFinding],
) -> None:
    """Revoke the demoted record_evidence pair, append the [Repair] turn.
    Symmetric across the ``missing_leader_or_rationale`` and
    ``leader_invalid`` branches.
    """
    if revoked_id:
        reasoner.revoke_last_tool_call(revoked_id)
    reasoner.append_repair(
        render_repair_message(policy=STOP_RECORD_EVIDENCE_POLICY, findings=findings)
    )


def missing_leader_or_rationale_findings(
    *, has_rationale: bool, has_leader: bool, grounded: list[str]
) -> list[RepairFinding]:
    """A ``record_evidence`` with no rationale or no leader object."""
    missing = [name for name, has in (("``rationale``", has_rationale),
                                      ("``leader`` object", has_leader)) if not has]
    return [
        RepairFinding(
            kind="missing_leader_or_rationale",
            offender_id="record_evidence",
            explanation="record_evidence has no " + " and no ".join(missing),
            context={
                "grounded": list(grounded),
                "lookup": True,
                "suggested_action_if_any": (
                    "carry on with a short visible-channel "
                    "acknowledgement"
                ),
            },
        )
    ]


def leader_invalid_findings(
    *, drops: list[dict], grounded: list[str]
) -> list[RepairFinding]:
    """A ``record_evidence`` whose leader the parser rejected, by the
    leader's drop (the first): an empty ``target_fid`` or ``prose_belief``
    is a missing field; otherwise the leader's fid is named as outside the
    grounded set."""
    leader = next((d for d in drops if d.get("role") == "leader"), {})
    reason = leader.get("reason")
    if reason in ("empty_target_fid", "empty_prose"):
        field_name = "target_fid" if reason == "empty_target_fid" else "prose_belief"
        return [
            RepairFinding(
                kind="leader_missing_field",
                offender_id="record_evidence_leader",
                explanation=f"record_evidence leader has an empty ``{field_name}``",
                context={"grounded": list(grounded), "lookup": True},
            )
        ]
    rejected_leader_fid = leader.get("target_fid")
    return [
        RepairFinding(
            kind="leader_target_fid_not_grounded",
            offender_id="record_evidence_leader",
            offender_value=rejected_leader_fid if isinstance(rejected_leader_fid, str) else "",
            explanation=(
                "record_evidence leader rejected; the "
                "leader's target_fid must be in the "
                "grounded set"
            ),
            context={"grounded": list(grounded), "lookup": True},
        )
    ]


#: A stop-round turn with no text and no tool call.
STOP_EMPTY_FINDINGS = [
    RepairFinding(
        kind="empty_turn",
        explanation=("no content and no tool_call on the visible channel"),
        context={
            "suggested_next_action": (
                "fire ``record_evidence`` with your current best "
                "ranked candidates, call a graph tool, or commit "
                "a short visible-channel acknowledgement as carry "
                "on"
            ),
        },
    )
]


# ---------------------------------------------------------------------------
# The Examiner: graph tools until ``done_grading``
# ---------------------------------------------------------------------------

EXAMINER_EMPTY_POLICY = RepairPolicy(template="empty-turn")
EXAMINER_TEXT_TURN_POLICY = RepairPolicy(template="protocol-shape")
EXAMINER_EMPTY_FINDINGS = [
    RepairFinding(
        kind="empty_turn",
        context={
            "suggested_next_action": (
                "emit a real tool call (search_features / "
                "get_feature_context) or "
                "``done_grading`` if you have enough "
                "evidence to commit the verdict"
            ),
        },
    )
]
EXAMINER_TEXT_TURN_FINDINGS = [
    RepairFinding(
        kind="invalid_tool_name",
        explanation=(
            "Examiner expects a tool call. Emit a "
            "world-state query or ``done_grading`` when you "
            "have enough evidence."
        ),
    )
]
