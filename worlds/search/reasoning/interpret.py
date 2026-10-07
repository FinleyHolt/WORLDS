"""Interpret: a Reasoner reads the instruction (§III-C "Interpretation", Algorithm 1 line 2).

Each Reasoner reads the instruction against a tile summary and any earlier
evidence and commits one plan (``packets.INTERPRET_PLAN_SCHEMA``): what is
sought, its anchors, its distinguishing features, and the segmentation
concepts perception looks for at every stop. The Reasoner's conversation
then carries on through Ground and Ask (``compiler.run_ground_and_ask``).
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

from worlds.search.reasoning.packets import INTERPRET_PLAN_SCHEMA, build_intel_packet
from worlds.search.reasoning.reasoner_agent import Reasoner
from worlds.sws.graph.model import ObjectGraph


@dataclass
class InterpretOutput:
    """What Interpret returns. Holds the live reasoner for Ground and Ask."""

    plan: dict
    reasoner: Reasoner
    instruction: str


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
    examiner_enabled: bool,
) -> InterpretOutput:
    """Run Interpret as one thinking + json_schema call.

    ``reasoner.step_structured`` raises on empty or non-JSON content; the
    compiler counts that Reasoner as a failed parse.
    """
    reasoner = Reasoner(
        vllm_url=vllm_url,
        model=reasoner_model,
        api_key=api_key,
        seed=seed,
        reasoner_index=reasoner_index,
        sensor_description=sensor_description,
        cancel_event=cancel_event,
        examiner_enabled=examiner_enabled,
    )

    packet = build_intel_packet(
        instruction,
        tile_summary,
        evidence_brief=evidence_brief,
        examiner_enabled=examiner_enabled,
    )
    reasoner.append_user(packet)

    plan = reasoner.step_structured(INTERPRET_PLAN_SCHEMA, schema_name="stage1_plan")

    return InterpretOutput(plan=plan, reasoner=reasoner, instruction=instruction)


def build_tile_summary(
    *,
    grid_shape: tuple[int, int],
    graph: ObjectGraph,
    cell_size_m: float,
) -> str:
    """Two lines for the Interpret packet: grid shape, and named/total
    counts per category. The bake's placeholder ``Building [<fid>]`` does
    not count as a name.
    """
    lines = [f"Tile: {grid_shape[0]}x{grid_shape[1]} cells, {cell_size_m}m each"]
    cat_counts: dict[str, int] = {}
    named_counts: dict[str, int] = {}
    for node in graph.nodes.values():
        cls = node.class_name
        cat_counts[cls] = cat_counts.get(cls, 0) + 1
        name = node.name
        if name and name != f"Building [{node.id}]":
            named_counts[cls] = named_counts.get(cls, 0) + 1
    if cat_counts:
        ordered = sorted(cat_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        parts = [
            f"{cat}({named_counts.get(cat, 0)} named / {total} total)"
            for cat, total in ordered
        ]
        lines.append("Categories: " + ", ".join(parts))
    return "\n".join(lines)


#: How many of the latest detections a fresh compile's brief lists.
EVIDENCE_BRIEF_ITEMS = 8


def render_evidence_brief(evidence_log: list) -> str:
    """The last :data:`EVIDENCE_BRIEF_ITEMS` detections on the log, one line
    each, for a fresh compile's Interpret packet."""
    if not evidence_log:
        return ""
    now = time.time()
    items = list(evidence_log)[-EVIDENCE_BRIEF_ITEMS:]
    out: list[str] = []
    for ev in items:
        age = max(0.0, now - float(ev.reference_time))
        age_label = f"{int(age)}s ago" if age < 120 else f"{int(age // 60)}m ago"
        body = (
            f"detection {ev.raw['label']!r} "
            f"confidence={float(ev.raw['confidence']):.2f}"
        )
        if len(body) > 240:
            body = body[:237] + "..."
        out.append(f"- [{ev.kind}:{ev.metadata['source']} {age_label}] {body}")
    return "\n".join(out)
