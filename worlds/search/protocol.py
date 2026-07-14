"""CompilerInput: the runtime -> compiler contract.

The compiler takes operator natural language plus a world-state
snapshot and produces an ordered tour over candidate observation
points. A deterministic broken filter drops reasoners whose
``tour_plan_observations`` reach no grounded question-tree leaves;
alive reasoners contribute observations to the tour synth.

CompilerInput fields:
  mission          natural-language query, under ``mission['instruction']``
  scene            unordered list of LabelMask records over the tile
  grid_shape       (H, W) of the tile
  sensor_config    sensor / platform config at step n
  evidence_log     accumulated evidence items from prior turns

Two contract-carried value objects live here alongside CompilerInput:

* ``RobotPose`` — the drone's world-frame state at compile time, carried
  on ``CompilerInput.robot_pose`` so view-relative modifiers (left/right/
  front/behind) can resolve their direction at query time. World x is
  east-positive metres, y north-positive, z altitude; ``yaw_deg`` 0 faces
  north (+y), 90 faces east (+x), increasing clockwise viewed from above
  (matches ``worlds.sws.geometry``).

* ``EvidenceItem`` — one evidence tuple e_i = (k_i, τ_i, y_i, m_i) from the
  object-tuple formalism's "Dynamic Inputs", accumulated on
  ``CompilerInput.evidence_log``.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TYPE_CHECKING, Union

if TYPE_CHECKING:
    from worlds.sws import LabelMask, WorldState


@dataclass(frozen=True)
class RobotPose:
    """Drone pose at the moment a CompilerInput is built."""

    x: float  # world east-positive metres
    y: float  # world north-positive metres
    z: float  # altitude metres
    yaw_deg: float
    pitch_deg: float = 0.0
    timestamp: float | None = None


EvidenceKind = Literal["text", "sensor_update", "anchor_grounded"]
_VALID_EVIDENCE_KINDS = {"text", "sensor_update", "anchor_grounded"}


@dataclass(frozen=True)
class EvidenceItem:
    """A single evidence observation e_i = (k_i, τ_i, y_i, m_i).

    Immutable after construction. ``SearchLoop.snapshot`` shallow-casts
    the engine's ``evidence_log`` into a tuple; producers must build a new
    ``EvidenceItem`` rather than mutate fields in place. ``metadata`` is a
    dict by necessity (heterogeneous m_i payload), so callers must not
    write into it post-construction either.

    ``kind`` values:
      - ``text``: operator intel / chat messages (y_i = string).
      - ``sensor_update``: per-step detection (y_i = detection payload).
      - ``anchor_grounded``: an anchor a prior compile left unresolved
        is grounded to a runtime node this turn
        (y_i = {anchor, resolved_to, confidence, ...}). The parser reads
        these on the next turn so the clause that queued the anchor can
        now cite the runtime node directly.
    """

    kind: EvidenceKind
    reference_time: float  # τ_i: wall-clock seconds the evidence refers to
    raw: Any  # y_i: raw content (text, detection payload, sensor frame handle)
    metadata: dict[str, Any] = field(default_factory=dict)  # m_i
    id: str = field(
        default_factory=lambda: uuid.uuid4().hex
    )  # stable cross-log reference

    def __post_init__(self) -> None:
        if self.kind not in _VALID_EVIDENCE_KINDS:
            raise ValueError(
                f"EvidenceItem.kind must be one of {sorted(_VALID_EVIDENCE_KINDS)}, "
                f"got {self.kind!r}"
            )


@dataclass
class CompilerInput:
    """Everything an approach needs to produce a tour over observation
    points."""

    mission: dict  # Carries Q under mission["instruction"]
    scene: list["LabelMask"]  # labelled masks over the tile grid
    grid_shape: tuple[int, int]  # (H, W) of the tile
    features: dict | None = None  # PRIOR TIER ONLY: per-feature metadata
    # keyed by open-vocab class name (e.g. "roads", "buildings", "pois").
    # This is the OSM/CityNav prebake. The compiler does not expect a
    # pre-merged catalogue here — it runs SAM per reasoner (Stage 1.5
    # in compile()) and folds detections into a per-reasoner
    # runtime_graph clone. Each reasoner ends up with its own
    # feature_index = prior tier + its own SAM tier; sibling reasoners
    # do not share SAM cache or feature_id namespace.
    tile_name: str | None = None  # Stable key for cross-call graph caching
    graph: object | None = None  # The world-state ObjectGraph: the prebake
    # seed (OSM / CityRefer) plus every in-flight detection upserted by the
    # caller via ``upsert_detected``. One graph; nodes carry ``provenance``
    # so prior, runtime, and confirmed features are distinguishable without
    # a second instance. Skips O(n^2) build when supplied.
    sensor_config: dict | str | None = None
    evidence_log: list[EvidenceItem] = field(default_factory=list)
    world_state: Union["WorldState", None] = (
        None  # W_n snapshot; preferred over loose fields
    )
    robot_pose: RobotPose | None = None  # current drone pose; required for
    # view-relative modifiers (left_of, right_of, front_of, behind)
    tile_origin_xy: tuple[float, float] | None = None  # (x_min, y_min) of the
    # tile in the same world frame as ``robot_pose``; needed to convert the
    # drone's world coords to grid (row, col). Defaults to (0.0, 0.0).
    cell_size_m: float | None = None  # grid cell size in metres; per-tile
    # value from the tile's ``_meta.json`` (also stored on
    # ``ObjectGraph.cell_size_m``).
    tile_georef: dict | None = None  # optional {"bbox": {"corners_wgs84": ...}}
    # consumed by ``point:``/``line:`` sources in feature_tour.
    satellite_view: object | None = None
    # Optional top-down RGB view of the tile. Opaque at the protocol
    # layer so worlds.search stays CityNav-agnostic; the compiler hands
    # it to the Stage-1.5 union pre-segment. None (the shipped bake
    # produces none) disables that pre-segment.
    objects_json_path: Path | None = None
    # Optional path to the CityRefer ``objects.json`` catalogue. The
    # caller (a benchmark adapter) supplies it so the greedy dashboard
    # builder can attach high-fidelity world-frame contours per
    # annotated object. Opaque dataset coupling stays in the caller;
    # ``None`` makes the contour overlay a no-op (the SPA falls back to
    # the grid-cell raster).
    step_idx: int = 0
    # Flight-step index of this compile turn. The compiler's checkpoint
    # store partitions on-disk artefacts under
    # ``<workdir>/compile/turn_<step_idx:04d>/``.
    observation_backend: str = field(kw_only=True)
    # Observation backend the runtime crops frames through at flight
    # time. Drives viewpoint-picker dispatch (perception.viewpoint):
    # ``"citynav_native"`` -> OrthographicPicker (target-centroid
    # overhead, no gimbal), the shipped backend. Required keyword; the
    # caller passes the backend the run is configured for.
    start_altitude_m: float | None = None
    # Altitude hint for the orthographic picker (citynav_native).
    # Caller passes the current runtime altitude_m so the picker emits
    # poses at the in-band altitude the drone is already flying at.
    # Carried in the request for backends that do not read it.
    ortho_ground_z_m: float | None = None
    # Per-block upstream ground datum (``GROUND_LEVEL[map]``) for the
    # orthographic picker (citynav_native). The picker sizes the
    # altitude-driven view square as ``2 * (alt - ground)`` from this
    # scalar, so it reads no per-object height prior. ``None`` for
    # backends that do not read it.
