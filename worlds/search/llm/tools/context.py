"""What a Find or Inspect call reads: the tile, the one graph, the pose.

The tools read the Structured World State and never write it (paper
§III-B). ``ToolContext`` holds the tile's prior features, the one graph of
prior and runtime objects, and the drone's pose, and derives once what every
call reads: the text index (``index``) and the priors the drone has looked
at. Callers build a fresh context per compile pass, so nothing derived here
outlives the graph state it was read from.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

from worlds.search.llm.tools.index import (
    _augment_index_with_detected,
    _build_feature_index,
)
from worlds.sws.graph.model import ObjectGraph
from worlds.sws.graph.provenance import build_confirmed_set


@dataclass(kw_only=True)
class ToolContext:
    """What every tool call reads; the feature index covers the prior
    ``features`` and the graph's detected nodes."""

    # The prior's rows by category, as the bake wrote them.
    features: dict = field(default_factory=dict)
    tile_name: str  # keys the per-tile caches
    _feature_index: dict = field(default_factory=dict, repr=False)
    # The prior plus every in-flight detection.
    graph: ObjectGraph = field(repr=False)
    # Prior ids the drone has looked at (``prior_confirmed``).
    _prebake_confirmed: set[str] = field(default_factory=set, repr=False)
    robot_pose: object | None = None  # RobotPose; Inspect's ``from_drone``
    tile_origin_xy: tuple[float, float] = (0.0, 0.0)
    cell_size_m: float  # the tile's metres per cell
    # One compile pass's raw answers by (tile, tool, canonical args), shared
    # by its Reasoners; ``None`` disables it.
    tool_result_cache: dict | None = field(default=None, repr=False)
    # ``{"hits", "misses"}`` of that cache, for the compile log.
    tool_cache_counters: dict | None = field(default=None, repr=False)
    # This reader's call count and the rows its answers returned
    # (``_seen_in_call``); :meth:`for_another_reader` starts it empty.
    dispatch_state: dict = field(
        default_factory=lambda: {"call": 0, "seen": {}}, init=False, repr=False
    )

    def __post_init__(self) -> None:
        self._feature_index = _build_feature_index(self.features)
        _augment_index_with_detected(self._feature_index, self.graph)
        self._prebake_confirmed = build_confirmed_set(self.graph)


    def for_another_reader(self) -> "ToolContext":
        """This context for another reader (a Reasoner's round at a stop):
        what it derived from the graph is shared, the dispatch state starts
        empty, so no reader is told it saw what another one read."""
        clone = copy.copy(self)
        clone.dispatch_state = {"call": 0, "seen": {}}
        return clone
