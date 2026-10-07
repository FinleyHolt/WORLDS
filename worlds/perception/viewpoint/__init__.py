"""Viewpoint picker subpackage.

``planner`` places one nadir pose over each requested target, a
coverage pool over a batch (``pick_viewpoint_set``), and solves the
collective tour over that pool.
"""

from __future__ import annotations

from worlds.perception.viewpoint.planner import ViewpointRequest

__all__ = [
    "ViewpointRequest",
]
