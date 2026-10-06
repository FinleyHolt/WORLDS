"""Runtime-neighbours block builder for the tour-end judge.

The judge prompt embeds a block listing every runtime
ObjectGraph node within radius of each candidate fid. This module
provides the renderer. No I/O.
"""

from __future__ import annotations

import math
from typing import Callable

from worlds.sws.graph.model import ObjectGraph
from worlds.sws.spatial import compass_bearing_deg


def _detection_label(node) -> str:
    """A detection's label and colour votes, from the node fields the
    Reasoner's stop packet reads (``stop_round.detections_in_view``):
    `` label='car' colour=red x3, white x1``; empty for a map feature,
    whose class is its own label."""
    if getattr(node, "provenance", "prebaked") == "prebaked":
        return ""
    tags = getattr(node, "tags", None) or {}
    label = str(getattr(node, "name", None) or tags.get("label") or getattr(node, "class_name", "?"))
    votes = (getattr(node, "semantic_attributes", None) or {}).get("color") or {}
    top = sorted(votes.items(), key=lambda kv: -int(kv[1]))[:2] if isinstance(votes, dict) else []
    colour = ", ".join(f"{k} x{v}" for k, v in top)
    return f" label={label!r}" + (f" colour={colour}" if colour else "")


def build_runtime_neighbours_block(
    candidates: list[tuple[str, tuple[float, float]]],
    runtime_graph: ObjectGraph,
    *,
    radius_m: float = 80.0,
    world_xy_resolver: Callable[[str], tuple[float, float] | None],
) -> str:
    """Render every runtime-graph node within ``radius_m`` of each
    candidate (fid, world_xy) pair.

    Each entry of ``candidates`` is a ``(fid, world_xy)`` tuple: every
    candidate a Reasoner ranks, then every object the Examiner named,
    paired with their resolved world coordinates.

    ``world_xy_resolver`` places a node in the world frame (a node carries
    only its grid ``centroid``), ``None`` when it does not ground.
    """
    if not candidates:
        return (
            "(no candidate a Reasoner ranked or the Examiner named "
            "places on the graph)"
        )

    radius_sq = float(radius_m) ** 2
    nodes = list(runtime_graph.nodes.items())
    lines: list[str] = []
    for fid, (cx, cy) in candidates:
        per_cand: list[str] = []
        for nid, node in nodes:
            if nid == fid:
                continue
            xy = world_xy_resolver(nid)
            if xy is None:
                continue
            dx = xy[0] - cx
            dy = xy[1] - cy
            d_sq = dx * dx + dy * dy
            if d_sq > radius_sq:
                continue
            distance = math.sqrt(d_sq)
            # World y is north, as a larger row is: the graph's compass.
            bearing = compass_bearing_deg(dy, dx)
            per_cand.append(
                f"    {nid} class={node.class_name or 'unknown'}{_detection_label(node)} "
                f"world_xy=({xy[0]:.1f}, {xy[1]:.1f}) "
                f"bearing={bearing:.0f}deg dist={distance:.0f}m "
                f"conf={float(node.confidence or 0.0):.2f}"
            )
        if per_cand:
            lines.append(f"  Neighbours of {fid} within {radius_m:.0f} m:")
            lines.extend(per_cand)
        else:
            lines.append(f"  Neighbours of {fid} within {radius_m:.0f} m: (none)")

    return "\n".join(lines)


__all__ = ["build_runtime_neighbours_block"]
