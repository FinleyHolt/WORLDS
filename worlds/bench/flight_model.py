"""Discrete flight-pose sampler for the CityNav runner.

``DiscreteFlightSimulator`` is the CityNav six-action sampler: each
iterator tick consumes one ``CityNavAction`` from the snap queue
(``move_forward 5 m``, ``turn_left 30 deg``, ``turn_right 30 deg``,
``ascend 2 m``, ``descend 2 m``, ``stop``) and applies it to the pose.
The pose deltas match the CityNav paper protocol exactly so the
trajectory log is leaderboard-submittable.

Kept robot-agnostic: no ROS, no perception, no benchmark-state imports.
The CityNav runner owns the mapping from ``FlightPose`` to raster crop,
perception, and belief compile.

Heading convention matches ``EpisodeState.heading_deg`` in the runner:
0 deg = +Y (north), clockwise-positive, degrees.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

from worlds.bench.action_snap import (
    CityNavAction,
    Pose,
    apply_action,
    snap_to_actions,
)


@dataclass
class FlightModelConfig:
    """Flight-model knobs. ``camera_hz`` only sets the nominal frame
    timestamp spacing (``FlightPose.t_s``); the discrete simulator's pose
    deltas are fixed by the CityNav action contract.

    ``arrival_tol_m`` is what the REPLAY reads to decide a leg is flown: how
    close counts as arrived. It is the action contract restated as a model
    field so the replay and the snapper share one number rather than two
    literals that drift apart -- it must equal the tolerance
    ``snap_to_actions`` snaps within.
    """

    camera_hz: float = 5.0
    #: How close to a waypoint counts as arrived. Also the final-approach
    #: overshoot: the approach stops anywhere within this distance SHORT of
    #: the target, so aiming one tolerance PAST the commit centers the
    #: achieved position on it instead of biasing every arrival away.
    arrival_tol_m: float = 2.5

    def __post_init__(self) -> None:
        if self.camera_hz <= 0.0:
            raise ValueError("camera_hz must be > 0")
        if self.arrival_tol_m <= 0.0:
            raise ValueError("arrival_tol_m must be > 0")

    @property
    def dt_s(self) -> float:
        return 1.0 / self.camera_hz


@dataclass(frozen=True)
class FlightPose:
    x: float
    y: float
    heading_deg: float
    frame_idx: int
    t_s: float
    # ``altitude_m`` is the pose AGL after applying the discrete action
    # this tick; ``action`` is the action name from the CityNav
    # six-element set.
    altitude_m: float | None = None
    action: str | None = None


class DiscreteFlightSimulator:
    """CityNav six-action sampler.

    Each ``__next__`` consumes one queued ``CityNavAction`` and yields a
    ``FlightPose`` carrying the post-action xy, altitude, heading, plus
    the emitted action name. The runner advances ``EpisodeState`` from
    those fields.

    ``set_next_target`` / ``set_tour`` invoke ``snap_to_actions`` against
    the current pose to enqueue the action sequence that drives the
    drone to the planner's next viewpoint. Optional ``altitude_m`` lets
    the caller request altitude changes that emit ``ascend`` /
    ``descend`` actions; omitted altitude keeps the current AGL.
    Dynamic-hover semantics: an exhausted queue yields ``stop`` actions
    until a new target lands.
    """

    def __init__(
        self,
        waypoints: list[tuple[float, float]],
        cfg: FlightModelConfig,
        start_pose: tuple[float, float, float],
        *,
        start_altitude_m: float = 0.0,
    ) -> None:
        self._cfg = cfg
        self._pose = Pose(
            x=float(start_pose[0]),
            y=float(start_pose[1]),
            altitude_m=float(start_altitude_m),
            heading_deg=float(start_pose[2]) % 360.0,
        )
        self._action_queue: list[CityNavAction] = []
        self._dynamic_mode = False
        self._done = False
        self._frame_idx = 0
        if waypoints:
            self.set_tour(list(waypoints))

    def _snap(self, target_xy: tuple[float, float], altitude_m: float | None) -> None:
        target = Pose(
            x=float(target_xy[0]),
            y=float(target_xy[1]),
            altitude_m=(
                float(altitude_m) if altitude_m is not None else self._pose.altitude_m
            ),
            heading_deg=self._pose.heading_deg,
        )
        actions, _achieved = snap_to_actions(self._pose, target)
        self._action_queue.extend(actions)

    def set_next_target(
        self,
        xy: tuple[float, float],
        *,
        altitude_m: float | None = None,
    ) -> None:
        """Replace any pending action queue with the snap to ``xy``."""
        self._action_queue = []
        self._snap(xy, altitude_m)
        self._dynamic_mode = True
        self._done = False

    def set_tour(
        self,
        waypoints: list[tuple[float, float]],
        *,
        altitudes_m: list[float] | None = None,
    ) -> None:
        """Snap every hop in ``waypoints`` from the current pose forward.

        ``altitudes_m`` is an optional per-waypoint AGL list; when
        omitted the snap holds altitude across the tour. Empty
        ``waypoints`` drops the queue and engages dynamic-hover.
        """
        self._action_queue = []
        if not waypoints:
            self._dynamic_mode = True
            self._done = False
            return
        running = self._pose
        for i, xy in enumerate(waypoints):
            alt = self._pose.altitude_m
            if altitudes_m is not None and i < len(altitudes_m):
                alt = float(altitudes_m[i])
            target = Pose(
                x=float(xy[0]),
                y=float(xy[1]),
                altitude_m=alt,
                heading_deg=running.heading_deg,
            )
            actions, achieved = snap_to_actions(running, target)
            self._action_queue.extend(actions)
            running = achieved
        self._dynamic_mode = True
        self._done = False

    def has_pending_target(self) -> bool:
        return bool(self._action_queue)

    def current_target_xy(self) -> tuple[float, float] | None:
        """Return the simulator's current target xy, or ``None`` when idle.

        ``DiscreteFlightSimulator`` doesn't carry a waypoint list; it
        owns a per-action queue snapped from the latest ``set_next_target``
        / ``set_tour`` call. The final action in the queue lands at the
        target snap, so we project it forward through the queue and
        return the resulting xy. With an empty queue the simulator
        hovers, so return ``None``.
        """
        if not self._action_queue:
            return None
        pose = self._pose
        for action in self._action_queue:
            pose = apply_action(pose, action)
        return (float(pose.x), float(pose.y))

    def lock_to_pose(self, xy: tuple[float, float]) -> None:
        """Drop the queue and freeze at the current pose (no movement).

        The runner uses this on commit to suppress further motion; the
        discrete pose stays where the snap drove it.
        """
        self._action_queue = []
        self._pose = Pose(
            x=float(xy[0]),
            y=float(xy[1]),
            altitude_m=self._pose.altitude_m,
            heading_deg=self._pose.heading_deg,
        )
        self._dynamic_mode = True
        self._done = False

    def __iter__(self) -> Iterator[FlightPose]:
        return self

    def __next__(self) -> FlightPose:
        if self._done:
            raise StopIteration
        if self._action_queue:
            action = self._action_queue.pop(0)
        elif self._dynamic_mode:
            action = CityNavAction.STOP
        else:
            self._done = True
            action = CityNavAction.STOP
        self._pose = apply_action(self._pose, action)
        out = FlightPose(
            x=self._pose.x,
            y=self._pose.y,
            heading_deg=self._pose.heading_deg,
            frame_idx=self._frame_idx,
            t_s=self._frame_idx * self._cfg.dt_s,
            altitude_m=self._pose.altitude_m,
            action=action.value,
        )
        self._frame_idx += 1
        return out
