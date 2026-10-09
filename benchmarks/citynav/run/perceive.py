"""Phase A of a pass: fly to every stop and perceive it (Algorithm 1, line 8).

§III-B, "Updates from perception", and §IV-A: the observation is the
north-up orthographic crop of the 0.1 m/px raster over a square whose side
is twice the height above the block's ground level, rendered at the requested
waypoint, not at the pose the executor reaches. Four steps, each over the
pass's stops in tour order: place (A1), render (A2), segment (A3), fold
(A4). Each stop keeps the pose its frame was rendered from, which the
Examiner's prep and the replay read. After the folds, ``run/graph.json``
places every detected node (:func:`write_detected_graph`).
"""

from __future__ import annotations

import dataclasses
import logging
import os
import time
from pathlib import Path
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from benchmarks.citynav.paths import rgbd_dir
from benchmarks.citynav.run.block import BLOCK_ASSET_FAULTS
from benchmarks.citynav.run.episode_setup import clamp_altitude
from worlds.perception.observation import crop_observation
from worlds.perception.ortho.detection_stamping import project_and_stamp_ortho_detections
from worlds.perception.ortho.ground_level import GROUND_LEVEL
from worlds.search.reasoning.errors import BlockAssetError
from worlds.search.reasoning.workdir import write_json_atomic

if TYPE_CHECKING:
    from benchmarks.citynav.dataset import CityNavEpisode
    from benchmarks.citynav.run.config import RunConfig
    from benchmarks.citynav.run.episode_setup import EpisodeState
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
    episode: CityNavEpisode,
    tile_frame,
    perception,
    search_loop,
    feature_tour: FeatureTour,
    first_cursor: int,
    first_step: int,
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
        frames, cfg=cfg, episode=episode, tile_frame=tile_frame, pass_idx=pass_idx
    )
    detections = segment_stops(observations, perception=perception, pass_idx=pass_idx)
    fold_stops(
        frames, observations, detections, state=state,
        search_loop=search_loop,
    )
    write_detected_graph(state=state, search_loop=search_loop)
    wall_s = time.perf_counter() - t0
    state.perception_s += wall_s
    log.info("perception pass=%d: %d stops in %.1fs", pass_idx, len(frames), wall_s)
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
    """A1: each stop's frame pose. An unresolved altitude or heading holds
    the previous pose's; every altitude is clamped (:func:`clamp_altitude`).
    The stop is rewritten with that pose, and the harness state moves to it."""
    ground_z = float(GROUND_LEVEL.get(episode.map_name, 0.0))
    frames: list[StopFrame] = []
    stops = list(enumerate(feature_tour.viewpoints[first_cursor:], start=first_cursor))
    for cursor, vp in stops:
        feature_tour.cursor = int(cursor)
        new_xy = (float(vp.xy[0]), float(vp.xy[1]))
        if vp.altitude_m is not None:
            new_alt = float(vp.altitude_m)
        else:
            new_alt = float(state.altitude_m)
        new_alt = clamp_altitude(new_alt, ground_z, cfg)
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
    pass_idx: int,
) -> list[Any]:
    """A2: each frame's north-up ortho crop; the frame's heading stays on
    the pose. A raster that cannot be read is a ``BlockAssetError``."""
    t_render_start = time.perf_counter()
    observations: list[Any] = []
    for frame in frames:
        try:
            obs = crop_observation(
                frame.pose_xy,
                altitude_m=frame.altitude_m,
                rgbd_dir=rgbd_dir(),
                map_name=episode.map_name,
                rgb_upscale_px=cfg.rgb_upscale_px,
                tile=tile_frame,
            )
        except BLOCK_ASSET_FAULTS as exc:
            raise BlockAssetError(f"{episode.map_name}: ortho: {exc}") from exc
        observations.append(obs)
    log.info(
        "phase_a round=%d: ortho render n=%d wall=%.2fs",
        pass_idx,
        len(frames),
        time.perf_counter() - t_render_start,
    )
    return observations


def segment_stops(
    observations: list[Any],
    *,
    perception,
    pass_idx: int,
) -> list[list]:
    """A3: one stateless ``/segment`` call per frame, in sequence (the client
    fans a frame's SAHI tiles across replicas). Identity across frames is
    the world-space tracker's."""
    t_detect_start = time.perf_counter()
    detections_per_frame: list[list] = []
    for obs in observations:
        detections_per_frame.append(perception.detect(obs))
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
    search_loop,
) -> None:
    """A4: each frame's masks projected onto the grid and folded into G
    (``SearchLoop.update_perception``), in order: each fold reads the graph
    the last one wrote."""
    for frame, obs, detections in zip(frames, observations, detections_per_frame):
        state.pose_xy = frame.pose_xy
        state.altitude_m = frame.altitude_m
        state.heading_deg = frame.yaw_deg

        tracked_projections = project_and_stamp_ortho_detections(
            detections,
            rgb=obs.rgb,
        )
        search_loop.update_perception(
            step_idx=frame.step_idx,
            pose_xy=state.pose_xy,
            detections=detections,
            projected_masks=tracked_projections,
            frame_rgb=np.asarray(obs.rgb),
            view_corners=obs.ortho_view_corners_xy,
        )
        state.belief_snapshot = search_loop.snapshot()
        state.detected_nodes_by_stop.append(len(_detected(state.graph)))


def _detected(graph) -> dict:
    return {fid: n for fid, n in graph.nodes.items() if n.provenance == "detected"}


def write_detected_graph(*, state: EpisodeState, search_loop) -> None:
    """``run/graph.json`` under ``SEARCH_COMPILE_WORKDIR``: every detected
    node as ``{fid: [x, y, class, observation_count, confidence]}``, its
    world position its centroid cell's centre. Only a fold changes a
    detected node, so the last pass's write is the episode's graph."""
    table = {
        fid: [*search_loop.world_xy_for_node(fid), n.class_name, int(n.observation_count),
              float(n.confidence)]
        for fid, n in _detected(state.graph).items()
    }
    write_json_atomic(Path(os.environ["SEARCH_COMPILE_WORKDIR"]) / "run" / "graph.json", table)
