"""Interpret: a Reasoner reads the instruction (§III-C "Interpretation", Algorithm 1 line 2).

Each launched Reasoner reads the operator's instruction against a short
summary of the tile and any evidence from earlier turns, and commits one
structured plan (``packets.INTERPRET_PLAN_SCHEMA``): what is sought, the
anchors that locate it, the features that distinguish it, and the short
segmentation concepts perception should look for at every stop (whose
union over the Reasoners the compiler freezes for the episode, line 4).
:func:`run_interpret` builds the Reasoner, whose conversation then carries
on through Ground and Ask (``reasoner_loop.run_ground_and_ask``). The
compiler renders the packet's two inputs once per compile and hands them to
every Reasoner: :func:`build_tile_summary` and :func:`render_evidence_brief`.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

from worlds.search.llm.tools import ToolContext, get_graph_summary
from worlds.search.reasoning.packets import INTERPRET_PLAN_SCHEMA, build_intel_packet
from worlds.search.reasoning.reasoner_agent import Reasoner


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
    examiner_enabled: bool = True,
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
    inp_features: dict,
    tile_name: str | None,
    graph: object | None,
    cell_size_m: float,
) -> str:
    """Render a compact tile-structure summary for the Interpret packet.

    Two lines: grid shape + per-category named/total counts. The reasoner
    uses the category line to decide whether ``features:category=`` is a
    viable source. The placeholder ``Building [<fid>]`` the bake gives an
    unnamed building is not a name.
    """
    ctx = ToolContext(
        grid_shape=grid_shape,
        features=inp_features,
        tile_name=tile_name,
        graph=graph,
        cell_size_m=cell_size_m,
    )
    summary = get_graph_summary(ctx)
    lines: list[str] = []
    lines.append(
        f"Tile: {summary['grid_size'][0]}x{summary['grid_size'][1]} cells, "
        f"{summary.get('cell_size_m', '?')}m each"
    )

    if ctx.graph is not None:
        cat_counts: dict[str, int] = {}
        named_counts: dict[str, int] = {}
        for node in ctx.graph.nodes.values():
            cls = str(getattr(node, "class_name", "") or "")
            if not cls:
                continue
            cat_counts[cls] = cat_counts.get(cls, 0) + 1
            name = getattr(node, "name", None)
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


def render_evidence_brief(evidence_log: list | None) -> str:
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
            f"detection {ev.raw.get('label', '?')!r} "
            f"confidence={ev.raw.get('confidence', '?')}"
        )
        if len(body) > 240:
            body = body[:237] + "..."
        out.append(f"- [{ev.kind}:{ev.metadata.get('source', '?')} {age_label}] {body}")
    return "\n".join(out)
