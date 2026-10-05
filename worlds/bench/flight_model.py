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

    ``set_next_target`` invokes ``snap_to_actions`` against the current
    pose to enqueue the action sequence that drives the drone to the
    next waypoint. Optional ``altitude_m`` lets the caller request
    altitude changes that emit ``ascend`` / ``descend`` actions; omitted
    altitude keeps the current AGL.
    Dynamic-hover semantics: an exhausted queue yields ``stop`` actions
    until a new target lands.
    """

    def __init__(
        self,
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

    def has_pending_target(self) -> bool:
        return bool(self._action_queue)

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
