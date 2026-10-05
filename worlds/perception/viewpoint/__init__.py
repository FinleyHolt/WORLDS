"""Viewpoint picker subpackage.

``orthographic`` places one nadir pose over each requested target
(``pick_viewpoint``) or a coverage pool over a batch (``pick_viewpoint_set``);
``planner`` solves the collective tour over that pool.
"""

from __future__ import annotations

from worlds.perception.viewpoint.base import (
    CandidatePose,
    ViewpointRequest,
    ViewpointResult,
)
from worlds.perception.viewpoint.orthographic import pick_viewpoint, pick_viewpoint_set

__all__ = [
    "CandidatePose",
    "ViewpointRequest",
    "ViewpointResult",
    "pick_viewpoint",
    "pick_viewpoint_set",
]
