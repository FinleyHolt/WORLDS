"""The discrete executor the replay flies.

:class:`DiscreteFlightSimulator` holds the drone's pose and the actions
pending to the next point: ``set_next_target`` replaces them with the snap
(:func:`~benchmarks.citynav.run.action_snap.snap_to_actions`) from the
current pose, and each ``step`` applies one of the CityNav six actions
(``move_forward 5 m``, ``turn_left 30 deg``, ``turn_right 30 deg``,
``ascend 2 m``, ``descend 2 m``; ``stop`` is free and never queued). The
pose deltas are the CityNav contract's. Altitudes are absolute z, as every
altitude in the flight path is, and the heading is degrees clockwise from
north (+y).
"""

from __future__ import annotations

from collections import deque

from benchmarks.citynav.run.action_snap import (
    CityNavAction,
    Pose,
    apply_action,
    snap_to_actions,
)


class DiscreteFlightSimulator:
    """The pose, and the actions pending to the point last set."""

    def __init__(self, start: Pose) -> None:
        self.pose = start
        self._pending: deque[CityNavAction] = deque()

    def set_next_target(self, xy: tuple[float, float], *, altitude_m: float) -> None:
        """Replace the pending actions with the snap to ``xy`` at ``altitude_m``."""
        target = Pose(float(xy[0]), float(xy[1]), float(altitude_m), self.pose.heading_deg)
        self._pending = deque(snap_to_actions(self.pose, target)[0])

    def has_pending_target(self) -> bool:
        return bool(self._pending)

    def step(self) -> Pose:
        """Fly the next pending action; the pose it reaches."""
        self.pose = apply_action(self.pose, self._pending.popleft())
        return self.pose
