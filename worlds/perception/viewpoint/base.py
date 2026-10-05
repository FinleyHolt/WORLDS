"""ViewpointRequest / ViewpointResult / CandidatePose.

The value objects the orthographic picker (``orthographic.py``) reads and
returns, and the collective planner (``planner.py``) consumes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


@dataclass(frozen=True)
class ViewpointRequest:
    """One observation's worth of input to ``pick_viewpoint``.

    Built by the caller (``tour_synth._build_viewpoint_request``) from one
    observation plus the resolver context. A nadir view has no facade or
    oblique angle to choose, so the request carries only where the target
    is and the altitude to view it from.

    Fields:
        target_fid: graph id of the target feature.
        target_xy: world (x, y) centroid of the target; the pose sits
            over it.
        altitude_hint_m: the per-episode in-band altitude the runtime
            will be flying at, output verbatim.
        picker_knobs: ``collective_ortho_margin_m`` and
            ``ortho_ground_z_m``, which size the view square.
    """

    target_fid: str
    target_xy: tuple[float, float]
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
