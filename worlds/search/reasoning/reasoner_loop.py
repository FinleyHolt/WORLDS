"""One Reasoner through Interpret, Ground and Ask, and its stop round (§III-C, Algorithm 1 lines 1–3 and 10).

Each of the L Reasoners the compiler launches is one persistent conversation
(``reasoner_agent.Reasoner``) taken through the paper's stages, one module
each:

  - Interpret (``interpret.run_interpret``, line 2): read the instruction,
    commit a plan and the segmentation concepts.
  - Ground (``ground.run_ground``, line 2): Find and Inspect over the
    Structured World State until ``done_querying``.
  - Ask (``ask.run_ask``, line 3): commit the tour plan, the questions
    about grounded objects and the observations that would answer them,
    through the validators of ``question_tree``.

Between Interpret and Ground the compiler freezes the concept union across
Reasoners (line 4), so :func:`run_ground_and_ask` is a second entry point
taking the Reasoner Interpret built. During the sweep the same conversation
takes one round per stop (:func:`advance_reasoner_one_round`, line 10).

There is no LLM critic: deterministic validators police every structured
commit, and a miss of the wire protocol gets a ``[Repair]`` turn
(``repair_turns``).
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field

from worlds.search.llm.tools import OPENAI_GRAPH_TOOLS, ToolContext
from worlds.search.reasoning.ask import expected_anchor_names, run_ask
from worlds.search.reasoning.errors import (
    RETRIABLE_LLM_ERRORS,
    ReasonerDropped,
    is_transient_infra,
    summarise_exc,
)
from worlds.search.reasoning.ground import MAX_GROUND_TOOL_TURNS, run_ground
from worlds.search.reasoning.interpret import InterpretOutput, run_interpret
from worlds.search.reasoning.packets import RECORD_EVIDENCE_TOOL
from worlds.search.reasoning.reasoner_agent import Reasoner
from worlds.search.reasoning.repair_turns import (
    STOP_EMPTY_FINDINGS,
    STOP_EMPTY_POLICY,
    commit_record_evidence_repair,
    commit_repair,
    leader_invalid_findings,
    missing_leader_or_rationale_findings,
)
from worlds.search.reasoning.tool_dispatch import (
    DispatchHistory,
    GroundToolHistory,
    dispatch_tool_calls,
)

log = logging.getLogger(__name__)

__all__ = [
    "MAX_GROUND_TOOL_TURNS",
    "InterpretOutput",
    "run_interpret",
    "run_ground_and_ask",
    "advance_reasoner_one_round",
    "AgentReply",
    "CandidateBelief",
    "CarryOnReply",
    "QuestionVerdict",
    "RecordEvidenceReply",
    "VERDICT_LEVELS",
]


def run_ground_and_ask(
    interpreted: InterpretOutput,
    *,
    ctx: ToolContext,
    reasoner_id: int | None = None,
    cancel_event: threading.Event | None = None,
    sam_concept_union: list[str] | None = None,
    delta_intel: str | None = None,
) -> dict:
    """Run Ground and then Ask on the Reasoner Interpret built.

    ``ctx`` is the per-reasoner tool context over the one world-state
    graph (prebake seed plus any in-flight detections the SAM pass
    upserted), so ``search_features`` / ``get_feature_context`` return
    the provenance-tagged surface the reasoner queries.

    When ``delta_intel`` is set this is a follow-on operator turn: the
    reasoner is the live persistent agent from a prior compile and already
    carries that turn's full transcript, so the new intel is appended as
    a continuation before the Ground tools packet. The reasoner is free to
    re-query the (now evidence-enriched) graph, resolve what it can,
    answer earlier questions, raise new ones, and re-commit a tour plan
    that reflects both turns. Single-turn calls leave ``delta_intel`` None.

    Returns a dict carrying ``transcript``, ``tour_plan_receipt`` (the
    accepted plan's bindings, or ``None``), ``tour_plan_observations``,
    ``questions``, ``reasoner`` (the live persistent agent), and
    ``dropped`` / ``dropped_reason`` / ``infra_fault`` (set when a stage
    drops the reasoner; the compiler treats a dropped reasoner as a failed
    slot in the ensemble, and ``infra_fault`` is the drop itself when the
    transport caused it).
    """
    reasoner = interpreted.reasoner
    # Refresh the reasoner's per-slot cancel hook for this Ground and Ask race.
    # The Interpret race owned an earlier event that is now done with;
    # the persistent reasoner instance carries forward across stages, so
    # we rebind it to the fresh slot event the Ground and Ask race issued.
    reasoner.cancel_event = cancel_event
    transcript = list(interpreted.transcript)
    rid_tag = f"r{reasoner_id}" if reasoner_id is not None else "h?"
    expected_anchors = expected_anchor_names(interpreted.plan)
    try:
        tool_history = run_ground(
            reasoner,
            ctx=ctx,
            rid_tag=rid_tag,
            transcript=transcript,
            n_anchors=len(expected_anchors),
            delta_intel=delta_intel,
        )
        plan = run_ask(
            reasoner,
            ctx=ctx,
            tool_history=tool_history,
            expected_anchors=expected_anchors,
            sam_concept_union=sam_concept_union,
            rid_tag=rid_tag,
            transcript=transcript,
        )
    except ReasonerDropped as drop:
        log.warning("%s dropped: %s", rid_tag, drop.reason)
        return {
            "transcript": transcript,
            "reasoner_messages": list(reasoner.messages),
            "reasoner": reasoner,
            "tour_plan_receipt": None,
            "tour_plan_observations": [],
            "questions": [],
            "dropped": True,
            "dropped_reason": drop.reason,
            # The drop itself when the transport caused it (raised ``from``
            # the last transport error), so the compiler can tell an outage
            # from a Reasoner that failed on its own output.
            "infra_fault": drop if is_transient_infra(drop) else None,
        }
    return {
        "transcript": transcript,
        "reasoner_messages": list(reasoner.messages),
        "reasoner": reasoner,
        "tour_plan_receipt": plan.receipt,
        "tour_plan_observations": plan.observations,
        "questions": plan.questions,
        "dropped": False,
        "dropped_reason": None,
        "infra_fault": None,
    }


# ---------------------------------------------------------------------------
# Persistent reasoner per-stop rounds
# ---------------------------------------------------------------------------
#
# The ``Reasoner`` instance that ran Ground and Ask stays alive across the whole
# episode. At each tour-stop arrival the runtime hands it a
# stop_decision packet (rendered by
# ``packets.build_stop_decision_packet``) and one round of
# tool calls; ``advance_reasoner_one_round`` is that round.
# The reasoner can:
#
#   - fire ``search_features`` / ``get_feature_context`` to refresh
#     its understanding of the world-state graph,
#   - commit ``record_evidence`` (overwrite this reasoner's current
#     ranked candidate list),
#   - or carry on (text turn with no terminal; the prior candidate
#     list stays in place).
#
# Strict tool-call mode on the serve enforces the terminal schema, so the
# reasoner's tool_call envelope IS the structured payload. The candidate
# list is sanitised against the caller's grounded-fid set.


VERDICT_LEVELS = (
    "strongly_supports",
    "weakly_supports",
    "neutral",
    "weakly_contradicts",
    "strongly_contradicts",
)


@dataclass(frozen=True)
class QuestionVerdict:
    """One per-(candidate, leaf-question) judgment with its evidence.

    ``verdict`` is the 5-level ``VERDICT_LEVELS`` ordinal the
    ``record_evidence`` schema declares; ``evidence`` is a 1-2 sentence
    prose snippet citing the records that drove the verdict. The
    load-bearing field is the prose, not the ordinal alone.
    """

    question_id: str
    verdict: str
    evidence: str
    contributing_atomic_ids: tuple[str, ...] = ()
    contributing_sweep_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class CandidateBelief:
    """One ranked candidate from a record_evidence commit.

    ``rank=0`` is the reasoner's current best guess for this reasoner;
    higher ranks are progressively weaker alternatives. The reasoner MUST
    list every candidate it has been told about (tour-plan bindings and
    examiner-cited ``detected_*`` masks) so the judge sees the
    reasoner's full reasoning trace, not just the rank-0 winner.

    ``question_verdicts`` carries the reasoner's per-leaf judgment for
    THIS candidate with the evidence sentence backing each verdict.
    The end-of-tour judge reads cross-reasoner disagreement on
    these verdicts as the load-bearing signal: when two reasoners
    rank A above B for different predicate reasons, the per-question
    verdicts expose which predicate they disagree on.
    """

    target_fid: str
    rank: int
    prose_belief: str
    question_verdicts: tuple[QuestionVerdict, ...] = ()


@dataclass(frozen=True)
class RecordEvidenceReply:
    """Reasoner fired ``record_evidence``. Carries the reasoner's CURRENT
    leader plus zero-to-four ranked alternatives for this reasoner. It
    overwrites the prior list on ``_State.reasoner_candidates[rid]``;
    carry-on replies leave the prior list in place. The end-of-tour
    judge reads every alive reasoner's last list to pick a
    target.

    The schema split (leader required, alternatives optional) makes
    "no leader yet" structurally unrepresentable: a reasoner with no
    preferred candidate must carry_on instead of firing this terminal.
    ``candidates`` is a flat view (leader at index 0, alternatives
    after) for downstream consumers that expect an ordered list.
    """

    leader: CandidateBelief
    alternatives: tuple[CandidateBelief, ...]
    rationale: str
    kind: str = field(default="record_evidence", init=False)

    @property
    def candidates(self) -> tuple[CandidateBelief, ...]:
        """Flat ranked view: leader (rank 0) then alternatives in order."""
        return (self.leader, *self.alternatives)


@dataclass(frozen=True)
class CarryOnReply:
    """No terminal fired this round. The reasoner's current candidate
    list stays in place; the tour proceeds unchanged.

    ``lost_to_transport`` is set when the round ended because the serve's
    transient failures outlasted its retries, not because the Reasoner
    chose to carry on; the search loop counts those rounds on the row.
    ``note`` is free text for the record."""

    note: str = ""
    lost_to_transport: bool = False
    kind: str = field(default="carry_on", init=False)


AgentReply = RecordEvidenceReply | CarryOnReply


def _capture_terminal_factory() -> tuple[dict, dict]:
    """Build a (captured, extra_dispatch) pair for the per-stop terminal.

    ``captured`` is mutated by the dispatch callback; the caller reads
    it after the dispatch round to decide whether ``record_evidence``
    fired.
    """
    captured: dict = {"terminal": None, "args": None}

    def _capture_record_evidence(args: dict) -> dict:
        captured["terminal"] = "record_evidence"
        captured["args"] = args
        return {"acknowledged": True}

    return captured, {"record_evidence": _capture_record_evidence}


def _recover_drifted_qid(qid: str, valid_leaf_ids: set[str]) -> str | None:
    """Recover a verdict whose ``question_id`` drifted from the leaf the reasoner
    actually authored (e.g. authored ``h3::q_class``, cited ``h3::q_class_long``).

    The reasoner occasionally echoes a leaf id with an extra or missing trailing
    token. Returns the single valid leaf in the same ``r{i}::`` namespace whose
    base id is a token-boundary prefix of the cited base (or vice versa); None
    when zero or more than one match, so an ambiguous drift is still dropped.
    This is a general tolerance for reasoner id drift, not tied to any phrasing.
    """

    def _split(i: str) -> tuple[str, str]:
        ns, _, base = i.rpartition("::")
        return ns, base

    q_ns, q_base = _split(qid)

    def _tok_prefix(a: str, b: str) -> bool:
        return a.startswith(b + "_") or b.startswith(a + "_")

    cands = [
        vid
        for vid in valid_leaf_ids
        if _split(vid)[0] == q_ns and _tok_prefix(q_base, _split(vid)[1])
    ]
    return cands[0] if len(cands) == 1 else None


def advance_reasoner_one_round(
    *,
    reasoner: Reasoner,
    user_message: str,
    ctx: ToolContext,
    grounded_fids: set[str] | None = None,
    valid_leaf_ids: set[str] | None = None,
    max_tool_turns: int = 8,
    rid_tag: str = "h?",
) -> AgentReply:
    """One round of a persistent reasoner conversation.

    Appends ``user_message`` to the reasoner's conversation, then iterates
    ``reasoner.step_tools`` until one of:

      - ``record_evidence`` fires -> returns the typed
        :class:`RecordEvidenceReply`,
      - the reasoner emits a non-empty text turn with no tool calls ->
        returns :class:`CarryOnReply` (the reasoner's prior candidate
        list stays in place),
      - ``max_tool_turns`` is reached -> returns :class:`CarryOnReply`,
      - persistent transient LLM failures bound out -> returns
        :class:`CarryOnReply`.

    There is no per-stop lock and no tour-tail revise. The reasoner is
    immortal across stops: every alive reasoner's last
    ``record_evidence`` payload feeds the end-of-tour cross-reasoner
    judge. Carry-on leaves the prior candidate list untouched.
    """
    tool_history = GroundToolHistory()
    dispatch_history = DispatchHistory()
    grounded_fids = set(grounded_fids or [])
    valid_leaf_ids = set(valid_leaf_ids or [])

    reasoner.append_user(user_message)

    captured, extra_dispatch = _capture_terminal_factory()
    tools: list[dict] = list(OPENAI_GRAPH_TOOLS)
    tools.append(RECORD_EVIDENCE_TOOL)
    terminal_names: set[str] = {"record_evidence"}

    transient_failures = 0
    MAX_ROUND_TRANSIENT = 6
    empty_turns = 0
    MAX_ROUND_EMPTY = STOP_EMPTY_POLICY.max_attempts

    for _ in range(max_tool_turns):
        try:
            result = reasoner.step_tools(tools, tool_choice="auto")
        except RETRIABLE_LLM_ERRORS as exc:
            transient_failures += 1
            log.warning(
                "%s stop_round transient LLM error %d/%d: %s",
                rid_tag,
                transient_failures,
                MAX_ROUND_TRANSIENT,
                summarise_exc(exc),
            )
            if transient_failures >= MAX_ROUND_TRANSIENT:
                return CarryOnReply(
                    note=f"transient_failures: {summarise_exc(exc)}",
                    lost_to_transport=True,
                )
            time.sleep(min(15.0, 0.5 + 2.0 * transient_failures))
            continue

        transient_failures = 0

        if result["kind"] == "tool_call":
            dispatch_tool_calls(
                reasoner,
                result["tool_calls"],
                ctx,
                extra_dispatch=extra_dispatch,
                history=tool_history,
                dispatch_history=dispatch_history,
                terminal_tool_names=frozenset(terminal_names),
            )
            terminal = captured.get("terminal")
            if terminal == "record_evidence":
                args = captured.get("args") or {}
                rationale = str(args.get("rationale") or "").strip()
                leader_raw = args.get("leader")
                alts_raw = args.get("alternatives") or []
                if not isinstance(alts_raw, list):
                    alts_raw = []

                grounded_summary = sorted(grounded_fids) if grounded_fids else []
                drops: list[dict] = []

                def _parse_one_candidate(
                    entry: dict, rank: int, role: str
                ) -> CandidateBelief | None:
                    """Sanitise one candidate dict against the grounded
                    set and the leaf-id set. Returns None and appends a
                    ``drops`` row when the entry must be rejected so the
                    demotion surfaces in runner.log.
                    """
                    fid = str(entry.get("target_fid") or "").strip()
                    if not fid:
                        drops.append({"reason": "empty_target_fid", "role": role})
                        return None
                    if grounded_fids and fid not in grounded_fids:
                        drops.append(
                            {
                                "target_fid": fid,
                                "reason": "not_grounded",
                                "role": role,
                            }
                        )
                        return None
                    prose = str(entry.get("prose_belief") or "").strip()
                    if not prose:
                        drops.append(
                            {
                                "target_fid": fid,
                                "reason": "empty_prose",
                                "role": role,
                            }
                        )
                        return None

                    raw_verdicts = entry.get("question_verdicts") or []
                    if not isinstance(raw_verdicts, list):
                        raw_verdicts = []
                    parsed_verdicts: list[QuestionVerdict] = []
                    for v in raw_verdicts:
                        if not isinstance(v, dict):
                            continue
                        qid = str(v.get("question_id") or "").strip()
                        if not qid:
                            continue
                        if valid_leaf_ids and qid not in valid_leaf_ids:
                            recovered = _recover_drifted_qid(qid, valid_leaf_ids)
                            if recovered is None:
                                drops.append(
                                    {
                                        "target_fid": fid,
                                        "question_id": qid,
                                        "reason": "verdict_qid_not_in_valid_leaves",
                                        "role": role,
                                    }
                                )
                                continue
                            qid = recovered
                        verdict_raw = str(v.get("verdict") or "").strip()
                        if verdict_raw not in VERDICT_LEVELS:
                            drops.append(
                                {
                                    "target_fid": fid,
                                    "question_id": qid,
                                    "reason": f"unrecognised_verdict:{verdict_raw!r}",
                                    "role": role,
                                }
                            )
                            continue
                        evidence = str(v.get("evidence") or "").strip()
                        if not evidence:
                            drops.append(
                                {
                                    "target_fid": fid,
                                    "question_id": qid,
                                    "reason": "empty_evidence",
                                    "role": role,
                                }
                            )
                            continue

                        def _clean_id_list(key: str) -> tuple[str, ...]:
                            raw_list = v.get(key) or []
                            if not isinstance(raw_list, list):
                                return ()
                            out: list[str] = []
                            for item in raw_list:
                                s = str(item or "").strip()
                                if s:
                                    out.append(s)
                            return tuple(out)

                        parsed_verdicts.append(
                            QuestionVerdict(
                                question_id=qid,
                                verdict=verdict_raw,
                                evidence=evidence,
                                contributing_atomic_ids=_clean_id_list(
                                    "contributing_atomic_ids"
                                ),
                                contributing_sweep_ids=_clean_id_list(
                                    "contributing_sweep_ids"
                                ),
                            )
                        )
                    return CandidateBelief(
                        target_fid=fid,
                        rank=rank,
                        prose_belief=prose,
                        question_verdicts=tuple(parsed_verdicts),
                    )

                # ``tool_choice="auto"`` engages no grammar enforcement on
                # tool arguments, so the reasoner can emit a
                # ``record_evidence`` envelope with missing or malformed
                # args (the tool parser extracts whatever XML parameters
                # it sees and serialises them verbatim).
                # Backstop both invariants (non-empty rationale, leader
                # object) before parsing. When the call is rejected,
                # revoke the dispatched assistant + tool turn pair from
                # the reasoner's history so the next ``step_tools`` does
                # not re-tokenise the demoted call; the next chat-
                # template render walks the history and would otherwise
                # keep seeing a tool call the framework already discarded.
                last = reasoner.messages[-1] if reasoner.messages else {}
                revoked_id = (
                    last.get("tool_call_id", "") if last.get("role") == "tool" else ""
                )
                if not rationale or not isinstance(leader_raw, dict):
                    log.warning(
                        "%s record_evidence demoted: reason=missing_leader_or_rationale "
                        "| has_leader=%s has_rationale=%s",
                        rid_tag,
                        isinstance(leader_raw, dict),
                        bool(rationale),
                    )
                    commit_record_evidence_repair(
                        reasoner=reasoner,
                        revoked_id=revoked_id,
                        findings=missing_leader_or_rationale_findings(
                            has_rationale=bool(rationale),
                            has_leader=isinstance(leader_raw, dict),
                            grounded=grounded_summary,
                        ),
                    )
                    captured["terminal"] = None
                    captured["args"] = None
                    continue

                leader = _parse_one_candidate(leader_raw, rank=0, role="leader")
                if leader is None:
                    log.warning(
                        "%s record_evidence demoted: reason=leader_invalid "
                        "| drops=%s grounded_set=%d fids",
                        rid_tag,
                        drops,
                        len(grounded_summary),
                    )
                    commit_record_evidence_repair(
                        reasoner=reasoner,
                        revoked_id=revoked_id,
                        findings=leader_invalid_findings(
                            drops=drops, grounded=grounded_summary
                        ),
                    )
                    # Retry within the same stop. The outer
                    # ``max_tool_turns`` loop owns the retry budget.
                    # If the cap is reached the loop falls through to
                    # ``CarryOnReply(max_tool_turns_capped)`` and the
                    # prior candidate list stays in place.
                    captured["terminal"] = None
                    captured["args"] = None
                    continue

                alternatives: list[CandidateBelief] = []
                for idx, entry in enumerate(alts_raw):
                    if not isinstance(entry, dict):
                        continue
                    cand = _parse_one_candidate(entry, rank=idx + 1, role="alternative")
                    if cand is not None:
                        alternatives.append(cand)

                if drops:
                    log.info(
                        "%s record_evidence alternative drops: %s | grounded_set=%d fids",
                        rid_tag,
                        drops,
                        len(grounded_summary),
                    )

                return RecordEvidenceReply(
                    leader=leader,
                    alternatives=tuple(alternatives),
                    rationale=rationale,
                )
            # Graph-tool calls only this turn; continue the loop.
            empty_turns = 0
            continue

        # Text turn (no tool calls). Non-empty text -> CarryOn.
        text = (result.get("content") or "").strip()
        if text:
            return CarryOnReply(note=text[:200])

        empty_turns += 1
        if empty_turns >= MAX_ROUND_EMPTY:
            return CarryOnReply(note="empty_turns_capped")
        commit_repair(
            reasoner=reasoner, policy=STOP_EMPTY_POLICY, findings=STOP_EMPTY_FINDINGS
        )

    return CarryOnReply(note="max_tool_turns_capped")
