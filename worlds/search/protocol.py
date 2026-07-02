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
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Union

from worlds.search.evidence import EvidenceItem
from worlds.search.pose import RobotPose

if TYPE_CHECKING:
    from worlds.sws import LabelMask, WorldState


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
    # Flight-step index of this compile turn. Used by the compiler's
    # run-checkpoint store to partition on-disk artefacts under
    # ``<workdir>/compile/turn_<step_idx:04d>/`` so a re-run with
    # ``--resume-from`` can skip earlier phases per-turn rather than
    # only on the last turn of an episode.
    resume_from: str | None = None
    # When set, the compiler skips every phase strictly before the named
    # one and reads its inputs from the per-turn checkpoint directory
    # instead. Allowed: ``segment``, ``ingest``. ``None`` (or
    # ``"stage1"``) runs the full pipeline. Raises FileNotFoundError if
    # a required checkpoint is missing.
    observation_backend: str = field(kw_only=True)
    # Observation backend the runtime crops frames through at flight
    # time. Drives viewpoint-picker dispatch (perception.viewpoint):
    # ``"flightsim"`` -> PerspectivePicker (voxel-grid standoff geometry,
    # gimbal aim); ``"citynav_native"`` -> OrthographicPicker
    # (target-centroid overhead, no gimbal). Defaults to ``"flightsim"``
    # so existing callers that don't pass this get the perspective path.
    start_altitude_m: float | None = None
    # Altitude hint for the orthographic picker (citynav_native).
    # Caller passes the current runtime altitude_m so the picker emits
    # poses at the in-band altitude the drone is already flying at.
    # The perspective picker ignores this -- it uses
    # ``TourSynthesizerConfig.voxel_picker_altitude_m`` instead.
    ortho_ground_z_m: float | None = None
    # Per-block upstream ground datum (``GROUND_LEVEL[map]``) for the
    # orthographic picker (citynav_native). The picker sizes the
    # altitude-driven view square as ``2 * (alt - ground)`` from this
    # scalar, so it reads no per-object height prior. ``None`` for the
    # perspective backend, which ignores it.
