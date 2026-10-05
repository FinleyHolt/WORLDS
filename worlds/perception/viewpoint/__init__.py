"""Viewpoint picker subpackage.

Module-per-sensor split: each observation backend has one picker, and the
orthographic one is the backend this tree ships. ``pick_viewpoint``
dispatches by ``ViewpointRequest.backend``; ``planner`` solves the
collective tour over the pickers' candidate poses.
"""

from __future__ import annotations

from worlds.perception.viewpoint.base import (
    CandidatePose,
    ViewpointPicker,
    ViewpointRequest,
    ViewpointResult,
)
from worlds.perception.viewpoint.dispatcher import pick_viewpoint, pick_viewpoint_set

__all__ = [
    "CandidatePose",
    "ViewpointPicker",
    "ViewpointRequest",
    "ViewpointResult",
    "pick_viewpoint",
    "pick_viewpoint_set",
]
