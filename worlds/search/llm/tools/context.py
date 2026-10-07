"""What a Find or Inspect call reads: the tile, the one graph, the pose.

The tools read the Structured World State and never write it (paper
§III-B). ``ToolContext`` holds the tile's prior features, the one graph of
prior and runtime objects, and the drone's pose, and derives once what every
call reads: the text index (``index``) and the priors the drone has looked
at. Callers build a fresh context per compile pass, so nothing derived here
outlives the graph state it was read from. ``get_graph_summary`` is the tile line the Interpret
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
    features: dict = field(default_factory=dict)  # the prior's rows by
    # category, as the bake wrote them (cells, centroid, name, OSM tags).
    # Open-vocab: any category key is allowed. The text index, the IDF
    # weights and the fuzzy fallback read it.
    tile_name: str = ""  # the tile's stable name; keys the per-tile caches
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
    # Inspect's ``from_drone`` is measured from it.
    tile_origin_xy: tuple[float, float] = (0.0, 0.0)
    cell_size_m: float = 0.0  # required; caller passes the tile's true value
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
        default_factory=lambda: {"call": 0, "seen": {}}, init=False, repr=False
    )
    # One reader's call count and the rows its answers have returned, which
    # ``render_tool_answer`` tags ``_seen_in_call`` on a later answer. A reader's
    # own: :meth:`for_another_reader` starts it empty.

    def __post_init__(self) -> None:
        if self.graph is None:
            raise ValueError("ToolContext needs the world-state graph")
        if not self.tile_name:
            raise ValueError("ToolContext needs the tile's name, which keys its per-tile caches")
        self._feature_index = _build_feature_index(self.features)
        # Detected nodes already live in the one graph; fold them into the
        # feature index so Find's text filter and ranking reach them
        # alongside prebake features.
        _augment_index_with_detected(self._feature_index, self.graph)
        # Read the observed priors once so every tool can tag a node
        # PRIOR vs PRIOR_CONFIRMED without rescanning the graph per call.
        self._prebake_confirmed = build_confirmed_set(self.graph)


    def for_another_reader(self) -> "ToolContext":
        """This context for another reader (a Reasoner's round at a stop):
        what it derived from the graph is shared, the dispatch state starts
        empty, so no reader is told it saw what another one read."""
        clone = copy.copy(self)
        clone.dispatch_state = {"call": 0, "seen": {}}
        return clone


def get_graph_summary(ctx: ToolContext) -> dict[str, Any]:
    """The tile's grid shape and cell size: the tile line the Interpret
    packet opens with (``interpret.build_tile_summary``)."""
    H, W = ctx.grid_shape
    return {"grid_size": [H, W], "cell_size_m": ctx.cell_size_m}
