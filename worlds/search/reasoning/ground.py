"""Ground: a Reasoner resolves its reading in the graph (§III-C "Map grounding", Algorithm 1 line 2).

After Interpret, each Reasoner is handed the Ground packet and resolves its
anchors to graph objects and enumerates candidate targets with Find and
Inspect (``search_features`` / ``get_feature_context``, read-only, over the
one Structured World State). :func:`run_ground` is that tool loop: it runs
until the Reasoner calls ``done_querying``, an explicit no-argument call
rather than an empty turn, so the model running out of ``<think>`` budget is
not mistaken for deliberate completion. Its misses are repaired
(``repair_turns``): an empty turn, a call written as prose, text where a
call was due, a call already made. ``GROUND_NUDGE_AT_TURN`` tool turns in,
the Reasoner is reminded once that the sentinel exists;
``MAX_GROUND_TOOL_TURNS`` is only a safety cap against a wedged Reasoner,
set high enough that a normal flow never hits it; every turn counts against
it, a repaired one included. The loop's record of Find
and Inspect (:class:`~worlds.search.reasoning.tool_dispatch.GroundToolHistory`)
is the grounded set Ask's plan is held to.
"""

from __future__ import annotations

import logging
import time

from worlds.search.llm.tools import OPENAI_GRAPH_TOOLS, ToolContext
from worlds.search.reasoning.errors import (
    RETRIABLE_LLM_ERRORS,
    ReasonerDropped,
    back_off_or_drop,
)
from worlds.search.reasoning.packets import DONE_QUERYING_TOOL, build_tools_packet
from worlds.search.reasoning.reasoner_agent import Reasoner
from worlds.search.reasoning.repair_turns import (
    GROUND_EMPTY_POLICY,
    GROUND_INVALID_TOOL_POLICY,
    GROUND_NUDGE_POLICY,
    GROUND_PROSE_POLICY,
    GROUND_TEXT_TURN_FINDINGS,
    commit_repair,
    ground_empty_findings,
    ground_nudge_findings,
    ground_prose_findings,
    prose_call_hits,
)
from worlds.search.reasoning.tool_dispatch import (
    DispatchHistory,
    GroundToolHistory,
    dispatch_tool_calls,
)

log = logging.getLogger(__name__)

MAX_GROUND_TOOL_TURNS: int = 60
GROUND_NUDGE_AT_TURN: int = 12
#: Consecutive empty turns before the Reasoner is dropped (``ground_no_progress``).
MAX_EMPTY_RESPONSES: int = 3
#: Consecutive transient LLM errors before the Reasoner is dropped.
MAX_GROUND_TRANSIENT: int = 12

# The mid-mission follow-on operator turn, appended before the TOOLS packet
# when the compiler forwards ``delta_intel``; ``{delta_intel}`` is the only
# interpolated field.
_FOLLOW_ON_INTEL_TEMPLATE = (
    "FOLLOW-ON OPERATOR INTEL (new report, mid-mission):\n"
    "{delta_intel}\n\n"
    "This is an update to the same search, not a new mission. "
    "Fold it into what you already established. Re-query the "
    "world-state graph as needed (it now carries anything seen "
    "in flight), resolve what this clarifies, answer or revise "
    "the questions you raised earlier, and raise new ones if the "
    "update demands them. You will then re-commit a tour plan "
    "covering the updated belief."
)


def _repair_text_turn(
    reasoner: Reasoner,
    text: str,
    *,
    tools: list[dict],
    tool_history: GroundToolHistory,
    empty_count: int,
) -> int:
    """Repair a turn with no tool call and return the new count of
    consecutive empty turns: an empty turn (almost always the ``<think>``
    budget spent; the third in a row drops the Reasoner), a call written
    as prose, or other text where a call was due."""
    if not text:
        empty_count += 1
        commit_repair(
            reasoner=reasoner,
            policy=GROUND_EMPTY_POLICY,
            findings=ground_empty_findings(tool_history.grounded_feature_ids()),
        )
        if empty_count >= MAX_EMPTY_RESPONSES:
            raise ReasonerDropped("ground_no_progress")
        return empty_count
    prose_hits = prose_call_hits(text, tools)
    if prose_hits:
        commit_repair(
            reasoner=reasoner,
            policy=GROUND_PROSE_POLICY,
            findings=ground_prose_findings(prose_hits),
        )
        return 0
    commit_repair(
        reasoner=reasoner,
        policy=GROUND_INVALID_TOOL_POLICY,
        findings=GROUND_TEXT_TURN_FINDINGS,
    )
    return 0


def run_ground(
    reasoner: Reasoner,
    *,
    ctx: ToolContext,
    rid_tag: str,
    transcript: list[dict],
    n_anchors: int,
    delta_intel: str | None = None,
) -> GroundToolHistory:
    """Run Ground's tool loop to ``done_querying`` (or the safety cap) and
    return its record of Find and Inspect.

    ``delta_intel`` (a follow-on operator report) is appended, before the
    Ground packet, to the live Reasoner's prior-turn conversation. Raises
    :class:`ReasonerDropped` after :data:`MAX_EMPTY_RESPONSES` empty turns
    in a row or :data:`MAX_GROUND_TRANSIENT` transient errors in a row.
    """
    tool_history = GroundToolHistory()
    ground_dispatch = DispatchHistory()
    log.info("%s ground begin (anchors=%d)", rid_tag, n_anchors)
    ground_t0 = time.monotonic()

    if delta_intel and delta_intel.strip():
        reasoner.append_user(
            _FOLLOW_ON_INTEL_TEMPLATE.format(delta_intel=delta_intel.strip())
        )
        transcript.append(
            {
                "stage": "tools",
                "kind": "follow_on_intel",
                "intel": delta_intel.strip(),
            }
        )

    reasoner.append_user(build_tools_packet())

    # The sentinel's callback sets the flag the loop reads after the batch.
    done_signal: list[bool] = [False]

    def _capture_done_querying(args: dict) -> dict:
        del args  # no params; named for symmetry with extra_dispatch
        done_signal[0] = True
        return {"acknowledged": True}

    ground_extra = {"done_querying": _capture_done_querying}
    ground_tools = OPENAI_GRAPH_TOOLS + [DONE_QUERYING_TOOL]

    turns = 0
    ground_tool_turns = 0
    nudged = False
    empty_response_count = 0
    transient_failures = 0
    while True:
        if turns >= MAX_GROUND_TOOL_TURNS:
            log.info(
                "%s ground cap reached after %d turns (%d with tool calls); "
                "transitioning to receipt commit",
                rid_tag,
                turns,
                ground_tool_turns,
            )
            transcript.append(
                {
                    "stage": "tools",
                    "kind": "ground_cap_reached",
                    "turns": turns,
                }
            )
            return tool_history

        try:
            result = reasoner.step_tools(ground_tools, tool_choice="auto")
        except RETRIABLE_LLM_ERRORS as exc:
            transient_failures += 1
            back_off_or_drop(
                exc,
                attempt=transient_failures,
                limit=MAX_GROUND_TRANSIENT,
                rid_tag=rid_tag,
                stage="ground",
                transcript=transcript,
            )
            continue
        transient_failures = 0
        turns += 1

        if result["kind"] != "tool_call":
            empty_response_count = _repair_text_turn(
                reasoner,
                (result.get("content") or "").strip(),
                tools=ground_tools,
                tool_history=tool_history,
                empty_count=empty_response_count,
            )
            continue

        events, _ = dispatch_tool_calls(
            reasoner,
            result["tool_calls"],
            ctx,
            extra_dispatch=ground_extra,
            history=tool_history,
            dispatch_history=ground_dispatch,
            terminal_tool_names=frozenset({"done_querying"}),
        )
        ground_tool_turns += 1
        empty_response_count = 0
        transcript.append({"stage": "tools", "kind": "tool_calls", "events": events})
        if done_signal[0]:
            log.info(
                "%s ground done_querying after %d tool turns (%dms)",
                rid_tag,
                ground_tool_turns,
                int((time.monotonic() - ground_t0) * 1000),
            )
            return tool_history
        # Fires once per Reasoner, so the model commits ``done_querying``
        # rather than leaving the hard cap to force the transition.
        if not nudged and ground_tool_turns >= GROUND_NUDGE_AT_TURN:
            commit_repair(
                reasoner=reasoner,
                policy=GROUND_NUDGE_POLICY,
                findings=ground_nudge_findings(
                    ground_tool_turns, tool_history.grounded_feature_ids()
                ),
            )
            nudged = True
