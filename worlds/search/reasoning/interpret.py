"""Interpret: a Reasoner reads the instruction (§III-C "Interpretation", Algorithm 1 line 2).

Each launched Reasoner reads the operator's instruction against a short
summary of the tile and any evidence from earlier turns, and commits one
structured plan (``packets.INTERPRET_PLAN_SCHEMA``): what is sought, the
anchors that locate it, the features that distinguish it, and the short
segmentation concepts perception should look for at every stop (whose
union over the Reasoners the compiler freezes for the episode, line 4).
:func:`run_interpret` builds the Reasoner, whose conversation then carries
on through Ground and Ask (``reasoner_loop.run_ground_and_ask``).
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

from worlds.search.reasoning.packets import INTERPRET_PLAN_SCHEMA, build_intel_packet
from worlds.search.reasoning.reasoner_agent import Reasoner


@dataclass
class InterpretOutput:
    """What Interpret returns. Holds the live reasoner for Ground and Ask."""

    plan: dict
    reasoner: Reasoner
    instruction: str
    transcript: list[dict] = field(default_factory=list)


def run_interpret(
    *,
    instruction: str,
    tile_summary: str,
    vllm_url: str,
    reasoner_model: str,
    api_key: str = "EMPTY",
    seed: int | None = None,
    reasoner_index: int | None = None,
    evidence_brief: str = "",
    sensor_description: str = "",
    cancel_event: threading.Event | None = None,
) -> InterpretOutput:
    """Run Interpret as one thinking + structured-output call.

    The reasoner reasons inside ``<think>...</think>`` over the operator
    instruction + tile summary + any prior-turn evidence, then commits
    an ``INTERPRET_PLAN_SCHEMA``-shaped JSON object after ``</think>``.
    xgrammar enforces the schema on the post-``</think>`` span.

    Returns the plan dict and the live reasoner. ``reasoner.step_structured``
    raises on empty / non-JSON content; the compiler catches that and
    counts the reasoner as a failed parse.
    """
    reasoner = Reasoner(
        vllm_url=vllm_url,
        model=reasoner_model,
        api_key=api_key,
        seed=seed,
        reasoner_index=reasoner_index,
        sensor_description=sensor_description,
        cancel_event=cancel_event,
    )

    packet = build_intel_packet(
        instruction,
        tile_summary,
        evidence_brief=evidence_brief,
    )
    reasoner.append_user(packet)

    plan = reasoner.step_structured(INTERPRET_PLAN_SCHEMA, schema_name="stage1_plan")

    transcript: list[dict] = [
        {"stage": "intel", "round": 0, "kind": "plan", "plan": plan},
    ]

    return InterpretOutput(
        plan=plan,
        reasoner=reasoner,
        instruction=instruction,
        transcript=transcript,
    )
