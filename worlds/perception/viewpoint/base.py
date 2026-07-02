"""ViewpointRequest / ViewpointResult / ViewpointPicker Protocol.

Shared types for the per-sensor viewpoint pickers. Dispatch is keyed on
``ViewpointRequest.backend`` (the observation backend string), not on a
property of the resolved ``SensorSpec`` -- under ``citynav_native`` the
runtime ignores the sensor and gimbal entirely so there is no spec to
read from, and the backend is already the architectural boundary that
decides which crop function runs at runtime.

"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, Sequence

import numpy as np

from worlds.perception.sensor_spec import SensorSpec


@dataclass(frozen=True)
class ViewpointRequest:
    """One observation's worth of input to ``pick_viewpoint``.

    Built by the caller (``tour_synth._pick_observation_pose``) from
    one ``Observation`` plus the resolver context. The dispatcher
    routes by ``backend``; each picker reads whichever fields it
    needs and ignores the rest.

    Fields:
        target_fid: cityref id of the target feature.
        target_xy: world (x, y) centroid of the target (orthographic
            picker uses this directly; perspective picker re-derives
            it from ``features[target_fid]``).
        features: per-class feature dict (CityRefer schema) from the
            runtime ObjectGraph; consumed by the perspective picker
            to build the voxel grid.
        bounds: (x_min, y_min, x_max, y_max) world bounds of the tile.
        cell_size_m: tile grid cell size in metres.
        height_map: optional (H, W) prebake heightmap. Determines
            ``grid_shape`` when present.
        view_intent: "top_down" / "side" / "any" — the perspective
            picker maps this onto a Johnson-pixel task; ortho ignores.
        view_face: "north" / "south" / "east" / "west" / "principal"
            / "any" — perspective picker may consult; ortho ignores.
        view_from_fid: optional reference fid for "look at X from Y"
            spatial-relation observations; perspective picker uses;
            ortho ignores.
        sensor: resolved SensorSpec (perspective picker uses HFOV /
            VFOV / mount pitch). ``None`` for backends whose runtime
            never reads a sensor (e.g. citynav_native).
        altitude_hint_m: the per-episode in-band altitude the runtime
            will be flying at. Orthographic picker outputs this
            verbatim; perspective picker may use it as the initial
            ``altitude_m`` for the multi-altitude lift loop (today
            tour_synth still passes the legacy 80 m via
            ``picker_knobs['altitude_m']``).
        backend: observation backend string the runtime will use to
            crop frames at flight time. Dispatch key.
        picker_knobs: opaque per-backend tuning bag. Today this is
            the ``voxel_picker_*`` block from ``TourSynthesizerConfig``
            consumed by the perspective picker; ortho ignores.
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
    backend: str
    picker_knobs: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ViewpointResult:
    """One picker's verdict for one ``ViewpointRequest``.

    ``diag`` is opaque per-backend. The perspective picker stamps the
    existing keys (``score, target_score, view_from_score,
    composition_score, target_hit_pixels, view_from_hit_pixels,
    component_diag, task, source``) so the SPA / ``tour.json`` /
    audit contract holds. The orthographic picker stamps a small
    payload with ``source = "orthographic_centroid"`` and the
    altitude / xy it picked.

    Gimbal aiming is intentionally NOT a field on this dataclass.
    Per-anchor gimbal pose is computed by
    ``tour_synth._attach_gimbal_to_stops`` after pose selection;
    that step is backend-aware (skips under ``citynav_native``).
    Keeping the result a single non-union type avoids leaking
    perspective-only fields into the schema.
    """

    pose_xy: tuple[float, float]
    altitude_m: float
    yaw_deg: float
    diag: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CandidatePose:
    """One candidate pose plus the set of observations it covers.

    ``pick_set`` yields a list of these for a batch of requests. The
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


class ViewpointPicker(Protocol):
    """One picker per observation backend.

    Implementations are registered with the dispatcher's ``_REGISTRY``
    under their backend string. ``pick`` returns ``None`` when no
    feasible pose is found (caller drops the observation -- matches
    the pre-existing tour_synth contract).

    ``pick_set`` is the collective-coverage entry point: given a list
    of requests with caller-minted ``req_keys``, return the pool of
    candidate poses (each with its ``coverage`` set computed against
    every req in the batch). The planner consumes the pool.
    """

    def pick(self, req: ViewpointRequest) -> ViewpointResult | None: ...

    def pick_set(
        self,
        reqs: Sequence[ViewpointRequest],
        req_keys: Sequence[str],
    ) -> list[CandidatePose]: ...
