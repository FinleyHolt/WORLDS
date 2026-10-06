"""Phase A of a pass: fly to every stop and perceive it (Algorithm 1, line 8).

Algorithm 1, line 8: at each stop of the tour T, *acquire observation;
update G from perception*. Paper §III-B, "Updates from perception": the
segmenter is prompted with the Reasoners' frozen concept union, its masks are
projected into the map frame, and the detections enter the Structured World
State there (:mod:`worlds.sws.graph.runtime`). §IV-A: the observation is the
north-up orthographic crop of the 0.1 m/px raster over a square whose side
is twice the height above the local surface, rendered at the requested
waypoint, not at the pose the executor reaches; the scored trajectory is
the replay's (:mod:`benchmarks.citynav.run.replay`).

The phase runs four steps, each over the pass's stops in tour order:

  place    (A1) each stop's pose: its altitude clamped to the band, an
           unresolved altitude or heading held from the stop before;
  render   (A2) the stop's ortho crop;
  segment  (A3) one ``/segment`` call per frame;
  fold     (A4) the masks projected onto the grid and folded into G
           through ``SearchLoop.update_perception``, in order, since each
           fold reads the graph the last one wrote.

Each stop keeps the pose its frame was rendered from, so the Examiner's prep
(:mod:`benchmarks.citynav.run.stop_round`) and the replay read that pose, a
Judge's appended stop (which names none) included.
"""

from __future__ import annotations

import dataclasses
import logging
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from benchmarks.citynav.paths import rgbd_dir
from benchmarks.citynav.run.block import BLOCK_ASSET_FAULTS
from worlds.perception.observation import crop_observation
from worlds.perception.ortho.detection_stamping import project_and_stamp_ortho_detections
from worlds.perception.ortho.ground_level import GROUND_LEVEL
from worlds.search.reasoning.errors import BlockAssetError

if TYPE_CHECKING:
    from benchmarks.citynav.dataset import CityNavEpisode
    from benchmarks.citynav.run.block import BlockAssets
    from benchmarks.citynav.run.config import RunConfig
    from benchmarks.citynav.run.episode_setup import EpisodeState
    from benchmarks.citynav.run.pass_sweep import StopClock
    from worlds.search.feature_tour import FeatureTour

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class StopFrame:
    """One stop's frame: the tour cursor of its stop, the pose it is
    rendered from, and its frame index (``step_idx``), which counts frames
    across the whole sweep."""

    cursor: int
    pose_xy: tuple[float, float]
    altitude_m: float
    yaw_deg: float
    step_idx: int


@dataclass(frozen=True)
class PassPerception:
    """What Phase A leaves for the rest of the pass: the stops' frames, in
    tour order, and how many of them held a detection."""

    frames: list[StopFrame]
    n_with_detections: int


def perceive_stops(
    *,
    cfg: RunConfig,
    state: EpisodeState,
    assets: BlockAssets,
    episode: CityNavEpisode,
    tile_frame,
    perception,
    search_loop,
    feature_tour: FeatureTour,
    first_cursor: int,
    first_step: int,
    clock: StopClock,
    pass_idx: int,
) -> PassPerception:
    """Phase A over the tour's stops from ``first_cursor`` on: place, render,
    segment, fold. ``first_step`` is the frame index the pass's first frame
    takes; the harness ``state`` is left at the last stop's pose."""
    t0 = time.perf_counter()
    frames = place_stops(
        cfg=cfg, state=state, episode=episode, feature_tour=feature_tour,
        first_cursor=first_cursor, first_step=first_step,
    )
    observations = render_stops(
        frames, cfg=cfg, episode=episode, tile_frame=tile_frame, clock=clock, pass_idx=pass_idx
    )
    detections = segment_stops(
        frames, observations, perception=perception, episode=episode, clock=clock, pass_idx=pass_idx
    )
    fold_stops(
        frames, observations, detections, state=state, assets=assets, episode=episode,
        tile_frame=tile_frame, search_loop=search_loop, clock=clock,
    )
    log.info(
        "quick-parallel Phase A round=%d done: %d frames over %d stops in %.1fs",
        pass_idx,
        len(frames),
        len(frames),
        time.perf_counter() - t0,
    )
    return PassPerception(
        frames=frames, n_with_detections=sum(1 for d in detections if list(d))
    )


def place_stops(
    *,
    cfg: RunConfig,
    state: EpisodeState,
    episode: CityNavEpisode,
    feature_tour: FeatureTour,
    first_cursor: int,
    first_step: int,
) -> list[StopFrame]:
    """A1: each stop's frame pose, one nadir frame per stop. An unresolved
    altitude holds the pose's (the upstream band, or the stop before), and
    every altitude is clamped to [ground + 1 m, ``altitude_cap_m``]; an
    unresolved heading holds too. The stop is rewritten with that pose, and
    the harness state moves to it. Nothing is rendered or recorded here:
    the replay rebuilds the trajectory after the sweep."""
    ground_z = float(GROUND_LEVEL.get(episode.map_name, 0.0))
    frames: list[StopFrame] = []
    stops = list(enumerate(feature_tour.viewpoints[first_cursor:], start=first_cursor))
    for cursor, vp in stops:
        feature_tour.cursor = int(cursor)
        new_xy = (float(vp.xy[0]), float(vp.xy[1]))
        if vp.altitude_m is not None:
            new_alt = float(vp.altitude_m)
        else:
            # Keep an unresolved stop at the held altitude (the
            # upstream band / the AGL cruise).
            new_alt = float(state.altitude_m)
        new_alt = float(
            min(max(new_alt, ground_z + 1.0), float(cfg.altitude_cap_m))
        )
        new_heading = (
            float(vp.heading_deg)
            if vp.heading_deg is not None
            else float(state.heading_deg)
        )
        feature_tour.viewpoints[cursor] = dataclasses.replace(
            vp, altitude_m=new_alt, heading_deg=new_heading
        )
        state.pose_xy = new_xy
        state.altitude_m = new_alt
        state.heading_deg = new_heading
        frames.append(
            StopFrame(
                cursor=cursor,
                pose_xy=new_xy,
                altitude_m=new_alt,
                yaw_deg=new_heading,
                step_idx=first_step + len(frames),
            )
        )
    return frames


def render_stops(
    frames: list[StopFrame],
    *,
    cfg: RunConfig,
    episode: CityNavEpisode,
    tile_frame,
    clock: StopClock,
    pass_idx: int,
) -> list[Any]:
    """A2: each frame's ortho crop, local cv2 over a shared mmap of the
    block's filled ortho (no render server). Every frame renders north-up
    (yaw 0); the frame's own heading stays on the pose, so the replay is
    unaffected. A raster that cannot be read is a ``BlockAssetError``."""
    t_render_start = time.perf_counter()
    observations: list[Any] = []
    for frame in frames:
        t0 = time.perf_counter()
        try:
            obs = crop_observation(
                frame.pose_xy,
                altitude_m=frame.altitude_m,
                rgbd_dir=rgbd_dir(),
                map_name=episode.map_name,
                rgb_upscale_px=cfg.rgb_upscale_px,
            )
        except BLOCK_ASSET_FAULTS as exc:
            raise BlockAssetError(f"{episode.map_name}: ortho: {exc}") from exc
        observations.append(obs)
        clock.spent(frame.cursor, "render", t0)
    for obs in observations:
        if obs is not None:
            obs.tile = tile_frame
    log.info(
        "phase_a round=%d: ortho render n=%d wall=%.2fs",
        pass_idx,
        len(frames),
        time.perf_counter() - t_render_start,
    )
    return observations


def segment_stops(
    frames: list[StopFrame],
    observations: list[Any],
    *,
    perception,
    episode: CityNavEpisode,
    clock: StopClock,
    pass_idx: int,
) -> list[list]:
    """A3: one ``/segment`` call per frame, in sequence. The client fans
    the frame's SAHI tiles out across replicas inside that call, so a frame
    already saturates the perception plane; batching frames on top would
    only add encoder VRAM pressure. The frames are disjoint (different
    stops, often far apart), so ``detect()`` is a stateless ``/segment``
    with no session; identity across frames is the world-space tracker's."""
    t_detect_start = time.perf_counter()
    detections_per_frame: list[list] = []
    for obs, frame in zip(observations, frames):
        t0 = time.perf_counter()
        detections_per_frame.append(
            perception.detect(
                obs, frame.pose_xy, instruction_hint=episode.description
            )
        )
        clock.spent(frame.cursor, "segment", t0)
    log.info(
        "phase_a round=%d: sequential detect n=%d wall=%.2fs total_dets=%d",
        pass_idx,
        len(observations),
        time.perf_counter() - t_detect_start,
        sum(len(d) for d in detections_per_frame),
    )
    return detections_per_frame


def fold_stops(
    frames: list[StopFrame],
    observations: list[Any],
    detections_per_frame: list[list],
    *,
    state: EpisodeState,
    assets: BlockAssets,
    episode: CityNavEpisode,
    tile_frame,
    search_loop,
    clock: StopClock,
) -> None:
    """A4: each frame's masks projected onto the grid (where the crop has a
    view square) and folded into G, the stop's perception recorded on the
    search loop. Sequential: each fold mutates the runtime graph and the
    loop's state the next one reads."""
    for frame, obs, detections in zip(frames, observations, detections_per_frame):
        state.step_idx = frame.step_idx
        state.pose_xy = frame.pose_xy
        state.altitude_m = frame.altitude_m
        state.heading_deg = frame.yaw_deg

        tracked_projections: dict[int, object] = {}
        if obs is not None and obs.ortho_view_corners_xy is not None:
            t0 = time.perf_counter()
            tracked_projections = project_and_stamp_ortho_detections(
                detections,
                view_corners_xy=obs.ortho_view_corners_xy,
                rgb=obs.rgb,
                tile=tile_frame,
            )
            clock.spent(frame.cursor, "project", t0)

        sensor_frames_rgb = (
            [np.asarray(obs.rgb)]
            if obs is not None and obs.rgb is not None
            else None
        )
        # Only the fold and the stop's recorded perception matter
        # here; the step's detections it returns go unread.
        t0 = time.perf_counter()
        search_loop.update_perception(
            step_idx=frame.step_idx,
            pose_xy=state.pose_xy,
            altitude_m=state.altitude_m,
            heading_deg=state.heading_deg,
            instruction=episode.description,
            detections=detections,
            projected_masks=tracked_projections,
            bounds_xy_min=(
                float(assets.bounds.x_min),
                float(assets.bounds.y_min),
            ),
            cell_size_m=float(assets.cell_size_m),
            grid_shape=tuple(assets.grid_shape),
            sensor_frames_rgb=sensor_frames_rgb,
            view_corners_by_wedge=(
                [obs.ortho_view_corners_xy]
                if obs is not None and obs.ortho_view_corners_xy is not None
                else None
            ),
        )
        clock.spent(frame.cursor, "fold", t0)
        state.belief_snapshot = search_loop.snapshot()
