"""CompilerInput: the runtime -> compiler contract.

The compiler takes operator natural language plus a world-state
snapshot and produces an ordered tour over candidate observation
points. A deterministic broken filter drops reasoners whose
``tour_plan_observations`` reach no grounded question-tree leaves;
alive reasoners contribute observations to the tour synth.

CompilerInput fields:
  mission          natural-language query, under ``mission['instruction']``
  grid_shape       (H, W) of the tile
  start_altitude_m the altitude the tour's views are placed at
  evidence_log     accumulated evidence items from prior turns

Two contract-carried value objects live here alongside CompilerInput:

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
    """Everything an approach needs to produce a tour over observation
    points."""

    mission: dict  # Carries Q under mission["instruction"]
    grid_shape: tuple[int, int]  # (H, W) of the tile
    # The altitude every tour pose is placed at: the runner's current
    # altitude, so the picker emits poses at the in-band altitude the
    # drone is already flying at.
    start_altitude_m: float
    features: dict | None = None  # the tile's prior features (the OSM
    # bake), keyed by open-vocab class name (e.g. "roads", "buildings",
    # "pois"); every Reasoner's tool context indexes them beside the
    # graph's detections.
    tile_name: str | None = None  # Stable key for cross-call graph caching
    graph: object | None = None  # The world-state ObjectGraph: the prebake
    # seed (OSM) plus every in-flight detection upserted by the
    # caller via ``upsert_detected``. One graph; nodes carry ``provenance``
    # so prior, runtime, and confirmed features are distinguishable without
    # a second instance. Skips O(n^2) build when supplied.
    evidence_log: list[EvidenceItem] = field(default_factory=list)
    robot_pose: RobotPose | None = None  # the drone's pose at compile time
    tile_origin_xy: tuple[float, float] | None = None  # (x_min, y_min) of the
    # tile in the same world frame as ``robot_pose``; needed to convert the
    # drone's world coords to grid (row, col). Defaults to (0.0, 0.0).
    cell_size_m: float | None = None  # grid cell size in metres; per-tile
    # value from the tile's ``_meta.json`` (also stored on
    # ``ObjectGraph.cell_size_m``).
    step_idx: int = 0
    # Flight-step index of this compile turn. The compiler's checkpoint
    # store partitions on-disk artefacts under
    # ``<workdir>/compile/turn_<step_idx:04d>/``.
    ortho_ground_z_m: float | None = None
    # Per-block upstream ground datum (``GROUND_LEVEL[map]``) for the
    # viewpoint picker. The picker sizes the altitude-driven view square
    # as ``2 * (alt - ground)`` from this scalar, so it reads no
    # per-object height prior.
