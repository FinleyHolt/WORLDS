"""The viewpoint picker: an orthographic nadir pose over the target.

Upstream CityNav's view square is altitude-driven (side = 2*(z -
ground_level)) and yaw-rotated; pitch is always nadir and there is no
gimbal. The picker's job collapses to "fly directly over the target's
centroid at the in-band altitude the runtime already sampled".

Upstream CityNav itself has no view-pose optimisation; the agent moves
toward predicted goal xy and looks nadir. The orthographic crop has no
facade and no oblique angle to optimise, so a request carries only the
target and the altitude.

Pure stdlib + Python primitives: the pick is plain arithmetic over the
target centroid.
"""

from __future__ import annotations

import logging
from typing import Sequence

from worlds.perception.viewpoint.base import CandidatePose, ViewpointRequest

log = logging.getLogger(__name__)


# Safety margin on the view-square half-side, in metres, so a target at the
# square's very edge does not count as covered.
_ORTHO_MARGIN_M = 5.0


def pick_viewpoint_set(
    reqs: Sequence[ViewpointRequest],
    req_keys: Sequence[str],
) -> list[CandidatePose]:
    """One candidate per req at its target centroid; coverage is
    every req whose target xy lands in this candidate's view square.

    The view square is altitude-driven (upstream's
    ``side = 2 * (alt - GROUND_LEVEL[map])``); ``req.ground_z_m`` is the
    per-block upstream ground datum. It is the same scalar the crop
    itself uses, so the picker reads no per-object height prior
    (nothing CityNav does not grant the agent). A safety margin of
    ``_ORTHO_MARGIN_M`` shrinks the half-side.
    """
    if len(reqs) != len(req_keys):
        raise ValueError(
            f"pick_viewpoint_set: len(reqs) != len(req_keys); {len(reqs)} vs {len(req_keys)}"
        )
    candidates: list[CandidatePose] = []
    for req_i in reqs:
        half_side = max(0.0, float(req_i.altitude_hint_m) - req_i.ground_z_m - _ORTHO_MARGIN_M)
        tx_i, ty_i = float(req_i.target_xy[0]), float(req_i.target_xy[1])
        coverage: set[str] = set()
        for j, req_j in enumerate(reqs):
            tx_j, ty_j = float(req_j.target_xy[0]), float(req_j.target_xy[1])
            if abs(tx_j - tx_i) <= half_side and abs(ty_j - ty_i) <= half_side:
                coverage.add(req_keys[j])
        candidates.append(
            CandidatePose(
                pose_xy=(tx_i, ty_i),
                altitude_m=float(req_i.altitude_hint_m),
                yaw_deg=0.0,
                coverage=frozenset(coverage),
            )
        )
    log.info(
        "pick_viewpoint_set: n_reqs=%d n_candidates=%d max_coverage=%d",
        len(reqs),
        len(candidates),
        max((len(c.coverage) for c in candidates), default=0),
    )
    return candidates
