"""A Reasoner's round at a stop (§III-C "Execution and verification", Algorithm 1 line 10).

The ``Reasoner`` that ran Interpret, Ground and Ask stays alive across the
whole episode. At each stop, after the Examiner has graded what the stop
observed, the sweep hands each kept Reasoner a stop packet
(``packets.build_stop_decision_packet``: the verdicts, the detections in
view, its question forest) and :func:`advance_reasoner_one_round` runs one
round of its conversation. The Reasoner treats the verdicts as weighted
evidence rather than decisions, and can:

  - fire ``search_features`` / ``get_feature_context`` to refresh its
    understanding of the world-state graph,
  - commit ``record_evidence``, overwriting its ranked candidate list (a
    leader and up to four alternatives, each with a verdict and evidence
    per question), the record the Judge reads (line 11),
  - or carry on (a text turn; its prior candidate list stays in place).

``tool_choice="auto"`` engages no grammar on tool arguments, so a
``record_evidence`` is parsed here: every candidate's fid must be grounded
and every verdict must cite one of its question leaves (a leaf id that
drifted by a trailing token is recovered). A call with no leader, no
rationale or an ungrounded leader is demoted: revoked from the history and
answered with a ``[Repair]`` turn (``repair_turns``), and the round goes on.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from worlds.search.llm.compactor import CompactionInfeasible
from worlds.search.llm.tools import OPENAI_GRAPH_TOOLS, ToolContext
from worlds.search.reasoning.errors import (
    RETRIABLE_LLM_ERRORS,
    is_transient_infra,
    summarise_exc,
)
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

#: Consecutive transport failures (each one call that outlasted the client's
#: retries) that end the round as lost to the transport. They spend no tool
#: turn: this is their own bound.
MAX_ROUND_TRANSIENT: int = 6
#: Consecutive empty turns that end the round.
MAX_ROUND_EMPTY: int = STOP_EMPTY_POLICY.max_attempts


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


@dataclass
class _CandidateParser:
    """Sanitises ``record_evidence`` candidates against the grounded set and
    the leaf-id set; every rejection lands in ``drops`` so the demotion
    surfaces in runner.log. An empty set checks nothing."""

    grounded_fids: set[str]
    valid_leaf_ids: set[str]
    drops: list[dict] = field(default_factory=list)

    def candidate(self, entry: dict, rank: int, role: str) -> CandidateBelief | None:
        """One candidate (a grounded fid with its prose belief), or ``None``."""
        fid = str(entry.get("target_fid") or "").strip()
        if not fid:
            self.drops.append({"reason": "empty_target_fid", "role": role})
            return None
        if self.grounded_fids and fid not in self.grounded_fids:
            self.drops.append({"target_fid": fid, "reason": "not_grounded", "role": role})
            return None
        prose = str(entry.get("prose_belief") or "").strip()
        if not prose:
            self.drops.append({"target_fid": fid, "reason": "empty_prose", "role": role})
            return None
        raw_verdicts = entry.get("question_verdicts") or []
        if not isinstance(raw_verdicts, list):
            raw_verdicts = []
        verdicts = []
        for v in raw_verdicts:
            if isinstance(v, dict):
                parsed = self._verdict(v, fid=fid, role=role)
                if parsed is not None:
                    verdicts.append(parsed)
        return CandidateBelief(
            target_fid=fid,
            rank=rank,
            prose_belief=prose,
            question_verdicts=tuple(verdicts),
        )

    def _verdict(self, v: dict, *, fid: str, role: str) -> QuestionVerdict | None:
        """One verdict: a question leaf (a drifted id recovered), a level of
        :data:`VERDICT_LEVELS` and its evidence; ``None`` when it has no
        question id or fails a check."""
        qid = str(v.get("question_id") or "").strip()
        if not qid:
            return None
        if self.valid_leaf_ids and qid not in self.valid_leaf_ids:
            recovered = _recover_drifted_qid(qid, self.valid_leaf_ids)
            if recovered is None:
                self._drop_verdict(fid, qid, "verdict_qid_not_in_valid_leaves", role)
                return None
            qid = recovered
        verdict_raw = str(v.get("verdict") or "").strip()
        if verdict_raw not in VERDICT_LEVELS:
            self._drop_verdict(fid, qid, f"unrecognised_verdict:{verdict_raw!r}", role)
            return None
        evidence = str(v.get("evidence") or "").strip()
        if not evidence:
            self._drop_verdict(fid, qid, "empty_evidence", role)
            return None
        return QuestionVerdict(
            question_id=qid,
            verdict=verdict_raw,
            evidence=evidence,
        )

    def _drop_verdict(self, fid: str, qid: str, reason: str, role: str) -> None:
        self.drops.append(
            {"target_fid": fid, "question_id": qid, "reason": reason, "role": role}
        )


def _read_record_evidence(
    reasoner: Reasoner,
    args: dict,
    *,
    call_id: str,
    grounded_fids: set[str],
    valid_leaf_ids: set[str],
    rid_tag: str,
) -> RecordEvidenceReply | None:
    """The reply a fired ``record_evidence`` carries, or ``None`` when it is
    demoted: no rationale or no leader object, or a leader the parser
    rejects. A demoted call (``call_id``) and its result are revoked before
    the ``[Repair]`` turn, so the next request does not re-tokenise a call
    the round already discarded (its dispatch ack read ``acknowledged``);
    a call made beside it in the same turn stays."""
    rationale = str(args.get("rationale") or "").strip()
    leader_raw = args.get("leader")
    alts_raw = args.get("alternatives") or []
    if not isinstance(alts_raw, list):
        alts_raw = []

    grounded_summary = sorted(grounded_fids) if grounded_fids else []
    parser = _CandidateParser(grounded_fids=grounded_fids, valid_leaf_ids=valid_leaf_ids)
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
            revoked_id=call_id,
            findings=missing_leader_or_rationale_findings(
                has_rationale=bool(rationale),
                has_leader=isinstance(leader_raw, dict),
                grounded=grounded_summary,
            ),
        )
        return None

    leader = parser.candidate(leader_raw, rank=0, role="leader")
    if leader is None:
        log.warning(
            "%s record_evidence demoted: reason=leader_invalid "
            "| drops=%s grounded_set=%d fids",
            rid_tag,
            parser.drops,
            len(grounded_summary),
        )
        commit_record_evidence_repair(
            reasoner=reasoner,
            revoked_id=call_id,
            findings=leader_invalid_findings(drops=parser.drops, grounded=grounded_summary),
        )
        return None

    alternatives: list[CandidateBelief] = []
    for idx, entry in enumerate(alts_raw):
        if not isinstance(entry, dict):
            continue
        cand = parser.candidate(entry, rank=idx + 1, role="alternative")
        if cand is not None:
            alternatives.append(cand)
    if parser.drops:
        log.info(
            "%s record_evidence alternative drops: %s | grounded_set=%d fids",
            rid_tag,
            parser.drops,
            len(grounded_summary),
        )
    return RecordEvidenceReply(
        leader=leader,
        alternatives=tuple(alternatives),
        rationale=rationale,
    )


def _last_call_id(tool_calls: list[dict], name: str) -> str:
    """The id of the turn's last call to ``name``: the one whose arguments
    the terminal's capture holds, since terminals run in the model's order."""
    for tc in reversed(tool_calls):
        if (tc.get("function") or {}).get("name") == name:
            return str(tc.get("id") or "")
    return ""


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

      - ``record_evidence`` fires and is accepted -> returns the typed
        :class:`RecordEvidenceReply` (a demoted one is repaired and the
        round goes on),
      - the reasoner emits a non-empty text turn with no tool calls ->
        returns :class:`CarryOnReply` (the reasoner's prior candidate
        list stays in place),
      - :data:`MAX_ROUND_EMPTY` empty turns in a row, or
        ``max_tool_turns`` turns -> returns :class:`CarryOnReply`,
      - :data:`MAX_ROUND_TRANSIENT` transport failures in a row ->
        returns :class:`CarryOnReply` marked ``lost_to_transport``,
      - a transcript no compaction fits under the Reasoner's budget ->
        returns :class:`CarryOnReply` (``compaction_infeasible``).

    A transport failure (``errors.is_transient_infra``: a call the serve's
    weather outlasted) spends no tool turn, so a hiccup the round rides out
    never caps a Reasoner short of its evidence; any other failed call (a
    reply that does not parse, a request the serve refused) is the model's
    turn, and spends it.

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

    transient_failures = 0
    empty_turns = 0
    turns = 0
    while turns < max_tool_turns:
        try:
            result = reasoner.step_tools(tools, tool_choice="auto")
        except CompactionInfeasible as exc:
            log.warning("%s stop_round compaction infeasible: %s", rid_tag, exc)
            return CarryOnReply(note="compaction_infeasible")
        except RETRIABLE_LLM_ERRORS as exc:
            if not is_transient_infra(exc):
                # The model's own failed turn, not the serve's weather.
                turns += 1
                transient_failures = 0
                log.warning(
                    "%s stop_round LLM error on turn %d/%d: %s",
                    rid_tag,
                    turns,
                    max_tool_turns,
                    summarise_exc(exc),
                )
                continue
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
            continue  # the serve's weather spends no tool turn
        transient_failures = 0
        turns += 1

        if result["kind"] == "tool_call":
            dispatch_tool_calls(
                reasoner,
                result["tool_calls"],
                ctx,
                extra_dispatch=extra_dispatch,
                history=tool_history,
                dispatch_history=dispatch_history,
                terminal_tool_names=frozenset({"record_evidence"}),
            )
            if captured.get("terminal") != "record_evidence":
                # Graph-tool calls only this turn; continue the loop.
                empty_turns = 0
                continue
            reply = _read_record_evidence(
                reasoner,
                captured.get("args") or {},
                call_id=_last_call_id(result["tool_calls"], "record_evidence"),
                grounded_fids=grounded_fids,
                valid_leaf_ids=valid_leaf_ids,
                rid_tag=rid_tag,
            )
            if reply is not None:
                return reply
            # Demoted: retry within the stop, under ``max_tool_turns``.
            captured["terminal"] = None
            captured["args"] = None
            continue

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
