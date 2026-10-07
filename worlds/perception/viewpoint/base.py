"""ViewpointRequest / CandidatePose.

The value objects the orthographic picker (``orthographic.py``) reads and
returns, and the collective planner (``planner.py``) consumes.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ViewpointRequest:
    """One grounded leaf's input to ``pick_viewpoint_set`` (built by
    ``tour_synth._build_viewpoint_request_for_leaf``): where the target is,
    the altitude to view it from, and the block's ground datum.

    Fields:
        target_xy: world (x, y) centroid of the target; the pose sits
            over it.
        altitude_hint_m: the per-episode in-band altitude the runtime
            will be flying at, output verbatim.
        ground_z_m: the block's ground datum, which with the altitude
            sizes the view square.
    """

    target_xy: tuple[float, float]
    altitude_hint_m: float
    ground_z_m: float


@dataclass(frozen=True)
class CandidatePose:
    """One candidate pose plus the set of observations it covers.

    ``pick_viewpoint_set`` yields a list of these for a batch of requests. The
    planner consumes the pool and picks a minimum cover whose total
    Hamiltonian path length from the start pose is minimum.

    ``coverage`` is the set of ``req_key`` strings (one per
    ``ViewpointRequest`` the caller numbered in the request batch).
    The caller owns key minting; the picker only reads / unions /
    intersects them.
    """

    pose_xy: tuple[float, float]
    altitude_m: float
    yaw_deg: float
    coverage: frozenset[str]
