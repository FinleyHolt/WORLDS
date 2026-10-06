"""What a Find or Inspect call reads: the tile, the one graph, the pose.

The tools read the Structured World State and never write it (paper
§III-B). ``ToolContext`` holds the tile's prior features, the one graph of
prior and runtime objects, and the drone's pose, and derives once what every
call reads: the text index (``index``), the priors the drone has looked at,
and each object's place in the drone's body frame. Callers build a fresh
context per compile pass, so nothing derived here outlives the graph state
it was read from. ``get_graph_summary`` is the tile line the Interpret
packet opens with.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

from worlds.search.llm.tools.index import (
    _augment_index_with_detected,
    _build_feature_index,
)
from worlds.sws.geometry import ViewFrame, compute_view_frames
from worlds.sws.graph.model import ObjectGraph
from worlds.sws.graph.provenance import build_confirmed_set


@dataclass
class ToolContext:
    """Shared state holding tile data that all tools query against.

    ``graph`` is the one world-state graph every tool reads (the caller
    always supplies it); the feature index comes from the prior
    ``features`` plus the graph's detected nodes, with no closed vocabulary
    assumed. ``grid_shape`` is the ``(H, W)`` frame.
    """

    grid_shape: tuple[int, int]  # (H, W)
    features: dict = field(default_factory=dict)  # per-feature metadata
    # (name/tags/cells/cell_count/centroid/bbox/geo/orientation). Open-vocab:
    # any category key is allowed. The text index, the IDF weights and the
    # fuzzy fallback read it.
    tile_name: str | None = None  # stable key for cross-call caching
    _feature_index: dict = field(default_factory=dict, repr=False)
    graph: ObjectGraph | None = field(default=None, repr=False)
    # The one world-state graph: prebake seed plus every in-flight detection.
    # Nodes carry ``provenance`` ("prebaked" / "detected"); the derived
    # PRIOR / PRIOR_CONFIRMED / RUNTIME state is computed via
    # ``worlds.sws.graph.provenance`` against ``_prebake_confirmed`` below.
    _prebake_confirmed: set[str] = field(default_factory=set, repr=False)
    # Prebake ids the drone has looked at (a percept landed on them). Computed
    # once in __post_init__; tools read it to tag each result PRIOR vs
    # PRIOR_CONFIRMED without rescanning the graph per call.
    robot_pose: object | None = None  # RobotPose; None when no pose available
    tile_origin_xy: tuple[float, float] = (0.0, 0.0)
    cell_size_m: float = 0.0  # required; caller passes the tile's true value
    view_frame_by_id: dict[str, ViewFrame] = field(default_factory=dict, repr=False)
    # Each graph node's place in the drone's body frame (Inspect's
    # ``view_frame``), computed in __post_init__ when ``robot_pose`` is set.
    # A new ToolContext per compile pass keeps it current and leaves the
    # ``ObjectGraph`` itself unannotated.
    tool_result_cache: dict | None = field(default=None, repr=False)
    # One compile pass's memo of (tile_name, tool_name,
    # canonicalized_args_json) -> the tool's raw answer, before this ctx's
    # seen-entity tags. ``None`` disables caching. Built per pass by the
    # ``WorldsCompiler`` and shared across all reasoners in it: the pass
    # reads one graph state from one pose, so the raw answer is the same
    # for every reasoner.
    tool_cache_counters: dict | None = field(default=None, repr=False)
    # ``{"hits": int, "misses": int}`` shared with the compiler so the
    # per-turn aggregate covers every reasoner. ``None`` when caching
    # is off.
    dispatch_state: dict = field(
        default_factory=lambda: {"turn": 0, "seen": {}}, init=False, repr=False
    )
    # One reader's call count and the objects its answers have named, which
    # ``dispatch_tool`` tags ``_seen_at_turn`` on a later answer. A reader's
    # own: :meth:`for_another_reader` starts it empty.

    def __post_init__(self) -> None:
        if self.graph is None:
            raise ValueError("ToolContext needs the world-state graph")
        self._feature_index = _build_feature_index(self.features)
        # Detected nodes already live in the one graph; fold them into the
        # feature index so Find's text filter and ranking reach them
        # alongside prebake features.
        _augment_index_with_detected(self._feature_index, self.graph)
        # Read the observed priors once so every tool can tag a node
        # PRIOR vs PRIOR_CONFIRMED without rescanning the graph per call.
        self._prebake_confirmed = build_confirmed_set(self.graph)
        # Auto-populate view-frame annotations for every graph node.
        # Empty when no drone pose is available; recomputed each turn since a
        # fresh ToolContext is built per compile() call.
        if self.robot_pose is not None and self.graph is not None:
            self.view_frame_by_id = _build_view_frame_index(
                self.graph,
                robot_pose=self.robot_pose,
                tile_origin_xy=self.tile_origin_xy,
                cell_size_m=self.cell_size_m,
            )


    def for_another_reader(self) -> "ToolContext":
        """This context for another reader (a Reasoner's round at a stop):
        what it derived from the graph is shared, the dispatch state starts
        empty, so no reader is told it saw what another one read."""
        clone = copy.copy(self)
        clone.dispatch_state = {"turn": 0, "seen": {}}
        return clone


def _build_view_frame_index(
    graph: ObjectGraph,
    *,
    robot_pose: object,
    tile_origin_xy: tuple[float, float],
    cell_size_m: float,
) -> dict[str, ViewFrame]:
    """Project every node centroid into the drone's body frame."""
    fids = list(graph.nodes.keys())
    if not fids:
        return {}
    centroids = [graph.nodes[fid].centroid for fid in fids]
    drone_x = float(getattr(robot_pose, "x", 0.0))
    drone_y = float(getattr(robot_pose, "y", 0.0))
    yaw = float(getattr(robot_pose, "yaw_deg", 0.0))
    frames = compute_view_frames(
        centroids,
        drone_x_m=drone_x,
        drone_y_m=drone_y,
        yaw_deg=yaw,
        tile_origin_xy=tile_origin_xy,
        cell_size_m=cell_size_m,
    )
    return dict(zip(fids, frames))


def get_graph_summary(ctx: ToolContext) -> dict[str, Any]:
    """The tile's grid shape and cell size: the tile line the Interpret
    packet opens with (``interpret.build_tile_summary``)."""
    H, W = ctx.grid_shape
    return {"grid_size": [H, W], "cell_size_m": ctx.cell_size_m}
