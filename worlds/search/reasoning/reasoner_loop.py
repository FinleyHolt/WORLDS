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
takes one round per stop (``stop_round.advance_reasoner_one_round``, line
10). This module is the Reasoner's surface for the compiler and the search
loop: it re-exports the stage entry points and the stop round's replies.

There is no LLM critic: deterministic validators police every structured
commit, and a miss of the wire protocol gets a ``[Repair]`` turn
(``repair_turns``).
"""

from __future__ import annotations

import logging
import threading

from worlds.search.llm.tools import ToolContext
from worlds.search.reasoning.ask import expected_anchor_names, run_ask
from worlds.search.reasoning.errors import ReasonerDropped, is_transient_infra
from worlds.search.reasoning.ground import MAX_GROUND_TOOL_TURNS, run_ground
from worlds.search.reasoning.interpret import InterpretOutput, run_interpret
from worlds.search.reasoning.stop_round import (
    VERDICT_LEVELS,
    AgentReply,
    CandidateBelief,
    CarryOnReply,
    QuestionVerdict,
    RecordEvidenceReply,
    advance_reasoner_one_round,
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
