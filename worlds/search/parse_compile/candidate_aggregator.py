"""Runtime-neighbours block builder for the tour-end judge.

The judge prompt embeds a block listing every runtime
ObjectGraph node within radius of each candidate fid. This module
provides the renderer and the geometry helpers it shares with the
rest of the parse-compile pipeline. No I/O.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Callable

log = logging.getLogger(__name__)


def _node_world_xy(node: Any) -> tuple[float, float] | None:
    """Best-effort world (x, y) extraction from a runtime-graph node."""
    if node is None:
        return None
    for attr in ("world_xy", "centroid_world_xy"):
        xy = getattr(node, attr, None)
        if isinstance(xy, (list, tuple)) and len(xy) >= 2:
            try:
                return float(xy[0]), float(xy[1])
            except (TypeError, ValueError):
                continue
    bbox = getattr(node, "world_bbox", None)
    if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
        try:
            x_lo, y_lo, x_hi, y_hi = (float(v) for v in bbox[:4])
            return (x_lo + x_hi) * 0.5, (y_lo + y_hi) * 0.5
        except (TypeError, ValueError):
            return None
    return None


def _flatten_attribute_votes(node: Any) -> dict[str, dict[str, int]]:
    """Return the attribute → value → vote-count map from a node.

    SAM detections that flowed through the runtime perception path
    accumulate attribute votes per detection class (colour, type, …)
    inside ``node.metadata`` or ``node.attribute_votes``. Either shape
    is acceptable; the dict-of-dict produced here is what the judge
    prompt renders.
    """
    if node is None:
        return {}
    votes = getattr(node, "attribute_votes", None)
    if isinstance(votes, dict) and votes:
        out: dict[str, dict[str, int]] = {}
        for attr_name, inner in votes.items():
            if not isinstance(inner, dict):
                continue
            normalised: dict[str, int] = {}
            for k, v in inner.items():
                try:
                    normalised[str(k)] = int(v)
                except (TypeError, ValueError):
                    continue
            if normalised:
                out[str(attr_name)] = normalised
        return out
    metadata = getattr(node, "metadata", None)
    if isinstance(metadata, dict):
        nested = metadata.get("attribute_votes")
        if isinstance(nested, dict):
            return _flatten_attribute_votes_from_dict(nested)
    return {}


def _flatten_attribute_votes_from_dict(
    votes: dict[str, Any],
) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for attr_name, inner in votes.items():
        if not isinstance(inner, dict):
            continue
        normalised: dict[str, int] = {}
        for k, v in inner.items():
            try:
                normalised[str(k)] = int(v)
            except (TypeError, ValueError):
                continue
        if normalised:
            out[str(attr_name)] = normalised
    return out


def _iter_nodes(runtime_graph: Any) -> list[tuple[str, Any]]:
    """Best-effort enumeration of (id, node) pairs in the runtime graph."""
    nodes_attr = getattr(runtime_graph, "nodes", None)
    if isinstance(nodes_attr, dict):
        return [(str(k), v) for k, v in nodes_attr.items()]
    if hasattr(runtime_graph, "iter_nodes"):
        try:
            return [(str(n.fid), n) for n in runtime_graph.iter_nodes()]
        except Exception:  # noqa: BLE001
            return []
    return []


def build_runtime_neighbours_block(
    candidates: list[tuple[str, tuple[float, float]]],
    runtime_graph: Any,
    *,
    radius_m: float = 80.0,
    world_xy_resolver: Callable[[str], tuple[float, float] | None] | None = None,
) -> str:
    """Render every runtime-graph node within ``radius_m`` of each
    candidate (fid, world_xy) pair.

    Each entry of ``candidates`` is a ``(fid, world_xy)`` tuple. Pass
    the list of distinct anchor fids the MLLM subagent touched during
    the tour, paired with their resolved world coordinates.

    ``world_xy_resolver`` resolves a neighbour node id to its world
    (x, y) when the node itself does not carry a stable ``world_xy``
    attribute (prebake nodes carry only grid-pixel ``centroid``).
    """
    if runtime_graph is None:
        return "(runtime graph unavailable; judge sees scene-scout prose only)"
    if not candidates:
        return (
            "(no candidates have a resolvable world_xy: the MLLM "
            "observations archive was empty or every anchor fid failed "
            "to resolve. Judge should rely on reasoner record_evidence "
            "verdicts only.)"
        )
    nodes_iter = _iter_nodes(runtime_graph)
    if not nodes_iter:
        return "(runtime graph has no node iterator; neighbour block empty)"

    radius_sq = float(radius_m) ** 2
    lines: list[str] = []
    for fid, xy_pair in candidates:
        if xy_pair is None:
            continue
        cx, cy = xy_pair
        per_cand: list[str] = []
        for nid, node in nodes_iter:
            if nid == fid:
                continue
            xy = _node_world_xy(node)
            if xy is None and world_xy_resolver is not None:
                xy = world_xy_resolver(nid)
            if xy is None:
                continue
            dx = xy[0] - cx
            dy = xy[1] - cy
            d_sq = dx * dx + dy * dy
            if d_sq > radius_sq:
                continue
            distance = math.sqrt(d_sq)
            bearing = math.degrees(math.atan2(dx, dy)) % 360.0
            label = (
                getattr(node, "class_label", None)
                or getattr(node, "class_name", None)
                or getattr(node, "label", None)
                or getattr(node, "category", None)
                or "unknown"
            )
            confidence = float(getattr(node, "confidence", 0.0) or 0.0)
            attr_votes = _flatten_attribute_votes(node)
            attr_str = ""
            if attr_votes:
                inner = []
                for attr_name, inner_votes in attr_votes.items():
                    ranked = sorted(inner_votes.items(), key=lambda kv: -kv[1])
                    inner.append(
                        f"{attr_name}={{"
                        + ", ".join(f"{k}:{v}" for k, v in ranked)
                        + "}"
                    )
                attr_str = " " + " ".join(inner)
            per_cand.append(
                f"    {nid} class={label} world_xy=({xy[0]:.1f}, {xy[1]:.1f}) "
                f"bearing={bearing:.0f}deg dist={distance:.0f}m "
                f"conf={confidence:.2f}{attr_str}"
            )
        if per_cand:
            lines.append(f"  Neighbours of {fid} within {radius_m:.0f} m:")
            lines.extend(per_cand)
        else:
            lines.append(f"  Neighbours of {fid} within {radius_m:.0f} m: (none)")

    if not lines:
        return "(no candidates have a resolvable world_xy)"
    return "\n".join(lines)


__all__ = ["build_runtime_neighbours_block"]
