"""A Reasoner's round at a stop (§III-C "Execution and verification", Algorithm 1 line 10).

Each kept Reasoner's conversation lives across the episode. At each stop,
after the Examiner has graded it, the Reasoner gets a stop packet
(``packets.build_stop_decision_packet``) and :func:`advance_reasoner_one_round`
runs one round: it may call Find/Inspect, commit ``record_evidence`` (a
ranked leader and up to four alternatives with per-question verdicts, which
the Judge reads, line 11), or carry on with a text turn.

``tool_choice="auto"`` engages no grammar, so ``record_evidence`` is parsed
here: every candidate's fid must be grounded and every verdict must cite one
of its leaves. A call with no leader, no rationale or an invalid leader is
demoted: revoked from the history and answered with a ``[Repair]`` turn.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Sequence

from worlds.search.llm.compactor import CompactionInfeasible
from worlds.search.llm.tools import OPENAI_GRAPH_TOOLS, ToolContext
from worlds.search.reasoning.errors import (
    RETRIABLE_LLM_ERRORS,
    is_transient_infra,
    summarise_exc,
)
from worlds.search.reasoning.packets import RECORD_EVIDENCE_TOOL, for_arm
from worlds.search.reasoning.reasoner_agent import Reasoner
from worlds.search.reasoning.repair_turns import (
    STOP_EMPTY_REPAIR,
    leader_invalid_repair,
    missing_leader_or_rationale_repair,
)
from worlds.search.reasoning.tool_dispatch import DispatchHistory, dispatch_tool_calls

log = logging.getLogger(__name__)

#: Consecutive transport failures that end the round as lost to the
#: transport; they spend no tool turn.
MAX_ROUND_TRANSIENT: int = 6
#: Consecutive empty turns that end the round (the first is repaired).
MAX_ROUND_EMPTY: int = 2


VERDICT_LEVELS = (
    "strongly_supports",
    "weakly_supports",
    "neutral",
    "weakly_contradicts",
    "strongly_contradicts",
)


@dataclass(frozen=True)
class QuestionVerdict:
    """One (candidate, leaf question) verdict from :data:`VERDICT_LEVELS`
    with the evidence sentence behind it."""

    question_id: str
    verdict: str
    evidence: str


@dataclass(frozen=True)
class CandidateBelief:
    """One ranked candidate from a ``record_evidence`` (``rank=0`` the
    leader) with its per-leaf verdicts."""

    target_fid: str
    rank: int
    prose_belief: str
    question_verdicts: tuple[QuestionVerdict, ...] = ()


@dataclass(frozen=True)
class RecordEvidenceReply:
    """An accepted ``record_evidence``: the leader and up to four
    alternatives, overwriting ``_State.reasoner_candidates[rid]``. The
    leader is required, so a Reasoner with no preference must carry on.
    """

    leader: CandidateBelief
    alternatives: tuple[CandidateBelief, ...]
    rationale: str

    @property
    def candidates(self) -> tuple[CandidateBelief, ...]:
        """Flat ranked view: leader (rank 0) then alternatives in order."""
        return (self.leader, *self.alternatives)


@dataclass(frozen=True)
class CarryOnReply:
    """No terminal fired; the prior candidate list stays. ``lost_to_transport``
    marks a round ended by transport failures (counted on the row)."""

    note: str = ""
    lost_to_transport: bool = False


AgentReply = RecordEvidenceReply | CarryOnReply


def _capture_terminal_factory() -> tuple[dict, dict]:
    """A ``(captured, extra_dispatch)`` pair: the callback records a fired
    ``record_evidence`` in ``captured``."""
    captured: dict = {"terminal": None, "args": None}

    def _capture_record_evidence(args: dict) -> dict:
        captured["terminal"] = "record_evidence"
        captured["args"] = args
        return {"acknowledged": True}

    return captured, {"record_evidence": _capture_record_evidence}


def _recover_drifted_qid(qid: str, valid_leaf_ids: set[str]) -> str | None:
    """The one leaf in ``qid``'s namespace whose id differs from it by
    trailing ``_`` tokens (authored ``h3::q_class``, cited
    ``h3::q_class_long``); ``None`` when zero or several match.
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
    """Checks ``record_evidence`` candidates against the grounded and leaf-id
    sets (an empty set checks nothing); every rejection lands in ``drops``."""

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
    listed_fids: Sequence[str],
    valid_leaf_ids: set[str],
    rid_tag: str,
) -> RecordEvidenceReply | None:
    """The reply a fired ``record_evidence`` carries, or ``None`` when it is
    demoted (call revoked, ``[Repair]`` appended listing ``listed_fids``)."""
    rationale = str(args.get("rationale") or "").strip()
    leader_raw = args.get("leader")
    alts_raw = args.get("alternatives") or []
    if not isinstance(alts_raw, list):
        alts_raw = []

    parser = _CandidateParser(grounded_fids=grounded_fids, valid_leaf_ids=valid_leaf_ids)
    if not rationale or not isinstance(leader_raw, dict):
        log.warning(
            "%s record_evidence demoted: reason=missing_leader_or_rationale "
            "| has_leader=%s has_rationale=%s",
            rid_tag,
            isinstance(leader_raw, dict),
            bool(rationale),
        )
        if call_id:
            reasoner.revoke_last_tool_call(call_id)
        reasoner.append_repair(missing_leader_or_rationale_repair(
            has_rationale=bool(rationale),
            has_leader=isinstance(leader_raw, dict),
            grounded=listed_fids,
        ))
        return None

    leader = parser.candidate(leader_raw, rank=0, role="leader")
    if leader is None:
        log.warning(
            "%s record_evidence demoted: reason=leader_invalid "
            "| drops=%s grounded_set=%d fids",
            rid_tag,
            parser.drops,
            len(grounded_fids),
        )
        if call_id:
            reasoner.revoke_last_tool_call(call_id)
        reasoner.append_repair(leader_invalid_repair(drops=parser.drops, grounded=listed_fids))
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
            len(grounded_fids),
        )
    return RecordEvidenceReply(
        leader=leader,
        alternatives=tuple(alternatives),
        rationale=rationale,
    )


def _last_record_evidence_id(tool_calls: list[dict]) -> str:
    """The id of the turn's last ``record_evidence`` call, whose arguments
    the capture holds (terminals run in call order)."""
    for tc in reversed(tool_calls):
        if (tc.get("function") or {}).get("name") == "record_evidence":
            return str(tc.get("id") or "")
    return ""


def advance_reasoner_one_round(
    *,
    reasoner: Reasoner,
    user_message: str,
    ctx: ToolContext,
    grounded_fids: set[str] | None = None,
    listed_fids: Sequence[str] = (),
    valid_leaf_ids: set[str] | None = None,
    max_tool_turns: int,
    rid_tag: str,
    examiner_enabled: bool,
) -> AgentReply:
    """One stop round: append ``user_message`` and step until an accepted
    ``record_evidence`` (:class:`RecordEvidenceReply`) or a
    :class:`CarryOnReply`: a text turn, :data:`MAX_ROUND_EMPTY` empty turns,
    ``max_tool_turns`` turns, :data:`MAX_ROUND_TRANSIENT` transport
    failures (``lost_to_transport``), or an infeasible compaction.

    A transport failure (``errors.is_transient_infra``) spends no tool
    turn; any other failed call is the model's turn and spends one.
    """
    dispatch_history = DispatchHistory()
    grounded_fids = set(grounded_fids or [])
    valid_leaf_ids = set(valid_leaf_ids or [])

    reasoner.append_user(user_message)

    captured, extra_dispatch = _capture_terminal_factory()
    tools: list[dict] = list(OPENAI_GRAPH_TOOLS)
    tools.append(for_arm(RECORD_EVIDENCE_TOOL, examiner_enabled))

    transient_failures = 0
    empty_turns = 0
    turns = 0
    while turns < max_tool_turns:
        try:
            result = reasoner.step_tools(tools)
        except CompactionInfeasible as exc:
            log.warning("%s stop_round compaction infeasible: %s", rid_tag, exc)
            return CarryOnReply(note="compaction_infeasible")
        except RETRIABLE_LLM_ERRORS as exc:
            if not is_transient_infra(exc):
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
                dispatch_history=dispatch_history,
                terminal_tool_names=frozenset({"record_evidence"}),
            )
            if captured.get("terminal") != "record_evidence":
                empty_turns = 0
                continue
            reply = _read_record_evidence(
                reasoner,
                captured.get("args") or {},
                call_id=_last_record_evidence_id(result["tool_calls"]),
                grounded_fids=grounded_fids,
                listed_fids=listed_fids,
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
        reasoner.append_repair(STOP_EMPTY_REPAIR)

    return CarryOnReply(note="max_tool_turns_capped")
