"""Viewpoint picker subpackage.

``orthographic`` places one nadir pose over each requested target, a
coverage pool over a batch (``pick_viewpoint_set``); ``planner`` solves the
collective tour over that pool.
"""

from __future__ import annotations

from worlds.perception.viewpoint.base import ViewpointRequest

__all__ = [
    "ViewpointRequest",
]
