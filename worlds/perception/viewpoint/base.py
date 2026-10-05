"""ViewpointRequest / ViewpointResult / CandidatePose.

The value objects the orthographic picker (``orthographic.py``) reads and
returns, and the collective planner (``planner.py``) consumes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from worlds.perception.sensor_spec import SensorSpec


@dataclass(frozen=True)
class ViewpointRequest:
    """One observation's worth of input to ``pick_viewpoint``.

    Built by the caller (``tour_synth._pick_observation_pose``) from
    one ``Observation`` plus the resolver context.

    Several fields (``view_intent``, ``view_face``, ``view_from_fid``,
    ``sensor``) are carried in the request contract but have no
    consumer in the orthographic picker; it uses only the target
    centroid, bounds, cell size, and altitude hint.

    Fields:
        target_fid: cityref id of the target feature.
        target_xy: world (x, y) centroid of the target; the
            orthographic picker uses this directly.
        features: per-class feature dict (CityRefer schema) from the
            runtime ObjectGraph. Carried in the request; the
            orthographic picker does not read it.
        bounds: (x_min, y_min, x_max, y_max) world bounds of the tile.
        cell_size_m: tile grid cell size in metres.
        height_map: optional (H, W) prebake heightmap. Determines
            ``grid_shape`` when present.
        view_intent: "top_down" / "side" / "any"; carried in the
            request; the orthographic picker ignores it.
        view_face: "north" / "south" / "east" / "west" / "principal"
            / "any"; carried in the request; the orthographic picker
            ignores it.
        view_from_fid: optional reference fid for "look at X from Y"
            spatial-relation observations; carried in the request, the
            orthographic picker ignores it.
        sensor: resolved SensorSpec. ``None`` for backends whose
            runtime never reads a sensor (e.g. ortho); the
            orthographic picker ignores it in any case.
        altitude_hint_m: the per-episode in-band altitude the runtime
            will be flying at. The orthographic picker outputs this
            verbatim.
        picker_knobs: the orthographic picker's tuning bag:
            ``collective_ortho_margin_m`` and ``ortho_ground_z_m``.
    """

    target_fid: str
    target_xy: tuple[float, float]
    features: Mapping[str, Sequence[Mapping[str, Any]]]
    bounds: tuple[float, float, float, float]
    cell_size_m: float
    height_map: np.ndarray | None
    view_intent: str
    view_face: str
    view_from_fid: str | None
    sensor: SensorSpec | None
    altitude_hint_m: float
    picker_knobs: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ViewpointResult:
    """One picker's verdict for one ``ViewpointRequest``.

    ``diag`` is the picker's payload: ``source =
    "orthographic_centroid"`` and the altitude / xy it picked. A nadir
    pose has no gimbal to aim.
    """

    pose_xy: tuple[float, float]
    altitude_m: float
    yaw_deg: float
    diag: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CandidatePose:
    """One candidate pose plus the set of observations it covers.

    ``pick_viewpoint_set`` yields a list of these for a batch of requests. The
    planner consumes the pool and picks a minimum cover whose total
    Hamiltonian path length from the start pose is minimum.

    ``coverage`` is the set of ``req_key`` strings (one per
    ``ViewpointRequest`` the caller numbered in the request batch).
    The caller owns key minting; the picker only reads / unions /
    intersects them. ``score`` is the picker's internal score against
    the *originating* req (the req that generated this candidate's
    pose); used only as a tie-break inside the planner.
    """

    pose_xy: tuple[float, float]
    altitude_m: float
    yaw_deg: float
    coverage: frozenset[str]
    score: float
    diag: dict[str, Any] = field(default_factory=dict)
