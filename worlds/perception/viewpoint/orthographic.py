"""Orthographic-nadir picker for the citynav_native observation backend.

Upstream CityNav's view square is altitude-driven (side = 2*(z -
ground_level)) and yaw-rotated; pitch is always nadir and there is no
gimbal. The picker's job collapses to "fly directly over the target's
centroid at the in-band altitude the runtime already sampled".

Upstream CityNav itself has no view-pose optimisation -- the agent moves
toward predicted goal xy and looks nadir. ``view_intent``,
``view_face``, ``view_from_fid``, and ``sensor`` are ignored on this
picker; the orthographic crop has no facade and no oblique angle to
optimise.

Pure stdlib + Python primitives: no numpy hot path, no torch, no GPU.
The dispatcher routes this picker in-process and never through the
pose-resolution server (the server's resident CUDA context exists for
the perspective raycast; ortho has no GPU work to amortise).
"""

from __future__ import annotations

import logging
from typing import Sequence

from worlds.perception.viewpoint.base import (
    CandidatePose,
    ViewpointRequest,
    ViewpointResult,
)

log = logging.getLogger(__name__)


# Default safety margin on the view-square half-side, in metres.
# Absorbs the yaw-warp jitter at the square's edge (the rotated square
# crops to a slightly smaller axis-aligned box). Overridable via
# ``req.picker_knobs["collective_ortho_margin_m"]``.
_DEFAULT_ORTHO_MARGIN_M = 5.0


class OrthographicPicker:
    """Citynav-native picker: target-centroid xy, in-band altitude, yaw 0."""

    def pick(self, req: ViewpointRequest) -> ViewpointResult | None:
        x, y = req.target_xy
        altitude_m = float(req.altitude_hint_m)
        log.info(
            "OrthographicPicker: target=%s pose=(%.1f, %.1f, %.1f) yaw=0.0",
            req.target_fid,
            float(x),
            float(y),
            altitude_m,
        )
        return ViewpointResult(
            pose_xy=(float(x), float(y)),
            altitude_m=altitude_m,
            yaw_deg=0.0,
            diag={
                "source": "orthographic_centroid",
                "target_xy": (float(x), float(y)),
                "altitude_m": altitude_m,
                "backend": req.backend,
            },
        )

    def pick_set(
        self,
        reqs: Sequence[ViewpointRequest],
        req_keys: Sequence[str],
    ) -> list[CandidatePose]:
        """One candidate per req at its target centroid; coverage is
        every req whose target xy lands in this candidate's view square.

        The view square is altitude-driven (upstream's
        ``side = 2 * (alt - GROUND_LEVEL[map])``); ``ground_z`` is the
        per-block upstream ground datum the caller supplies as
        ``picker_knobs["ortho_ground_z_m"]`` (defaults to 0). It is the
        same scalar the crop itself uses, so the picker reads no
        per-object height prior — nothing CityNav does not grant the
        agent. A safety margin of
        ``picker_knobs["collective_ortho_margin_m"]`` (default 5 m)
        shrinks the half-side to absorb yaw-warp edge jitter.
        """
        if len(reqs) != len(req_keys):
            raise ValueError(
                f"pick_set: len(reqs) != len(req_keys); {len(reqs)} vs {len(req_keys)}"
            )
        candidates: list[CandidatePose] = []
        for i, (req_i, key_i) in enumerate(zip(reqs, req_keys)):
            ground_z = float(req_i.picker_knobs.get("ortho_ground_z_m", 0.0) or 0.0)
            margin_m = float(
                req_i.picker_knobs.get(
                    "collective_ortho_margin_m", _DEFAULT_ORTHO_MARGIN_M
                )
            )
            half_side = max(0.0, float(req_i.altitude_hint_m) - ground_z - margin_m)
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
                    score=float(len(coverage)),
                    diag={
                        "source": "orthographic_centroid",
                        "originating_key": key_i,
                        "half_side_m": half_side,
                        "ground_z_m": ground_z,
                        "margin_m": margin_m,
                        "backend": req_i.backend,
                    },
                )
            )
        log.info(
            "OrthographicPicker.pick_set: n_reqs=%d n_candidates=%d max_coverage=%d",
            len(reqs),
            len(candidates),
            max((len(c.coverage) for c in candidates), default=0),
        )
        return candidates
