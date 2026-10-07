"""CompilerInput: what the loop hands the compiler, and the two value
objects it carries:

* ``RobotPose``: the drone's world-frame state at compile time, carried
  on ``CompilerInput.robot_pose``: the tour starts from it, and Inspect
  measures an object's ``from_drone`` from it on the compass. World x is
  east-positive metres, y north-positive, z altitude; ``yaw_deg`` 0 faces
  north (+y), 90 faces east (+x), increasing clockwise viewed from above.

* ``EvidenceItem``: one detection folded into the graph, accumulated on
  ``CompilerInput.evidence_log``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class RobotPose:
    """Drone pose at the moment a CompilerInput is built."""

    x: float  # world east-positive metres
    y: float  # world north-positive metres
    z: float  # altitude metres
    yaw_deg: float


@dataclass(frozen=True)
class EvidenceItem:
    """One detection a stop folded into the graph, e_i = (k_i, τ_i, y_i, m_i).

    ``kind`` is ``sensor_update``; ``raw`` carries the detection's
    ``label`` and ``confidence`` and ``metadata`` its ``source`` tier. A
    fresh compile's Interpret packet reads the log as its evidence brief
    (``interpret.render_evidence_brief``): before takeoff it is empty, and
    a flight that re-tasks with no Reasoner armed compiles afresh over it.
    """

    kind: str
    reference_time: float  # τ_i: wall-clock seconds the evidence refers to
    raw: dict[str, Any]  # y_i
    metadata: dict[str, Any] = field(default_factory=dict)  # m_i


@dataclass
class CompilerInput:
    """Everything a compile reads."""

    mission: dict  # the instruction, under mission["instruction"]
    grid_shape: tuple[int, int]  # (H, W) of the tile
    # The drone's current altitude (m), at which every tour pose is placed.
    start_altitude_m: float
    # The tile's prior features (the OSM bake), keyed by class name.
    features: dict
    tile_name: str  # keys the per-tile caches
    # The one ObjectGraph: the prior plus every in-flight detection.
    graph: object
    robot_pose: RobotPose  # the drone's pose at compile time
    # (x_min, y_min) of the tile in ``robot_pose``'s world frame.
    tile_origin_xy: tuple[float, float]
    cell_size_m: float  # metres per grid cell
    # Upstream ground datum (m, ``GROUND_LEVEL[map]``); the viewpoint picker
    # sizes the view square as ``2 * (alt - ground)``.
    ortho_ground_z_m: float
    evidence_log: list[EvidenceItem] = field(default_factory=list)
    # Names the turn's records directory, ``compile/turn_<step_idx:04d>/``.
    step_idx: int = 0
