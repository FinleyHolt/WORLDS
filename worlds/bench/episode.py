"""Episode-level harness state for the CityNav runner.

Pose, visit history, episode bookkeeping, and a reference to the prior
graph live here. Belief, the runtime graph, scout / lock state, paint
layers, parse-compile artefacts, and the rest of the autonomy state
machine live on the ``SearchLoop``; the runner mirrors a frozen
``SearchSnapshot`` onto ``belief_snapshot`` so the post-episode scoring
can read it through one indirection.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from worlds.search import SearchSnapshot, UnresolvedAnchor, UnresolvedAnchorQueue
from worlds.perception.sensor_spec import SensorSpec
from worlds.sws.graph.model import ObjectGraph

__all__ = [
    "EpisodeState",
    "UnresolvedAnchor",
    "UnresolvedAnchorQueue",
]


@dataclass
class EpisodeState:
    pose_xy: tuple[float, float]
    altitude_m: float
    graph: ObjectGraph  # frozen prior graph (prebaked OSM/CityRefer)
    visited_xy: list[tuple[float, float]] = field(default_factory=list)
    step_idx: int = 0
    heading_deg: float = 0.0  # 0 = facing north (+y); derived from motion vector.
    # Camera spec resolved from cfg.sensor at episode start; its
    # ``description`` is patched into the reasoner/scout system prompts.
    sensor_spec: SensorSpec | None = None
    # Mirror of ``SearchLoop.snapshot()`` written each step. Scoring
    # reads autonomy state through this field.
    belief_snapshot: SearchSnapshot | None = None

    def record_visit(self) -> None:
        self.visited_xy.append(self.pose_xy)
