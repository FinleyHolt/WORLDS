"""RobotPose: the drone's world-frame state at compile time.

Carried on ``CompilerInput.robot_pose`` and threaded through to the
``ExtendedExecutor`` so view-relative transforms (left/right/front/behind)
can resolve their direction at query time.

Convention matches ``world_state.geometry``:
- World x is east-positive metres, y is north-positive metres, z is altitude.
- ``yaw_deg`` 0 = facing north (+y), 90 = facing east (+x), increasing
  clockwise viewed from above.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RobotPose:
    """Drone pose at the moment a CompilerInput is built."""

    x: float  # world east-positive metres
    y: float  # world north-positive metres
    z: float  # altitude metres
    yaw_deg: float
    pitch_deg: float = 0.0
    timestamp: float | None = None
