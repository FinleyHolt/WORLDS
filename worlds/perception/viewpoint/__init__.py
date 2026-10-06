"""Viewpoint picker subpackage.

``orthographic`` places one nadir pose over each requested target, a
coverage pool over a batch (``pick_viewpoint_set``); ``planner`` solves the
collective tour over that pool.
"""

from __future__ import annotations

from worlds.perception.viewpoint.base import CandidatePose, ViewpointRequest
from worlds.perception.viewpoint.orthographic import pick_viewpoint_set

__all__ = [
    "CandidatePose",
    "ViewpointRequest",
    "pick_viewpoint_set",
]
