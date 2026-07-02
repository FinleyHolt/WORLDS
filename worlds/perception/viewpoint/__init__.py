"""Viewpoint picker subpackage.

Module-per-sensor split: each observation backend has one picker.
``pick_viewpoint`` dispatches by ``ViewpointRequest.backend``.

Primitives shared across pickers (voxel grid + raycast, CityRefer prior
overlay) live alongside the pickers because they exist to serve picker
scoring + the picker's MLLM-diagnostic overlay.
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
