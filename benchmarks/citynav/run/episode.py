"""One CityNav episode: the engine behind ``worlds-bench``.

This is NOT the CLI: :mod:`benchmarks.citynav.run.cli` is the split loop and
calls into here once per episode (through ``episode_runner``). Everything
below is the single-episode pipeline.

Per episode:
  1. Load the block (:func:`load_block_assets`, the graph, its mask cache)
     and sample the start altitude. A baseline policy takes the loaded
     episode from here (:data:`benchmarks.citynav.run.config.POLICIES`).
  2. Pre-flight compile: the reasoner ensemble grounds the instruction
     against the prebaked world-state graph and synthesizes one sensing
     tour (``tour.json``).
  3. Compliant-parallel sweep: Phase A renders each stop's ortho nadir
     crop, segments it and folds the masks into the graph; Phases B and C
     run each stop's Examiner and every Reasoner's round at it; Phase D
     calls the Judge to commit a target.
  4. :func:`benchmarks.citynav.run.replay.synthesize_compliant_trajectory`
     replays the immutable tour + committed transit as a discrete 6-action
     flight under the action budget (``max_steps``), yielding the
     submittable trajectory (the drone's stop pose ``final_pos_xy``, scored
     as the ``pos_to_goal`` family) and the committed predicted goal
     ``pred_xy`` (``snap.confirmed_target_xy``, scored as the
     ``pred_to_goal`` family) that :mod:`benchmarks.citynav.scoring` scores.

The public names are the seam the other harnesses build on: a baseline
(``baselines/seam.py``) flies its episode through :class:`EpisodeState`,
:func:`make_perception` and :func:`finish_episode`; a flight
(``benchmarks/flight/harness.py``) loads its block and builds its compiler
and segmenter through :func:`load_block_assets`, :func:`build_compiler` and
:func:`make_perception`.

Prereqs: CityNav data fetched + baked (scripts/fetch_upstream.sh +
scripts/bake_data.sh), an OpenAI-compatible vision LLM endpoint, and a
SAM 3.1 segmentation server at ``SAM_SERVER_URL``.
"""

from __future__ import annotations

import dataclasses
import importlib
import json
import logging
import math
import os
import time
import traceback
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks.citynav.dataset import CityNavEpisode, parse_episode
from benchmarks.citynav.paths import rgbd_dir, tile_stem
from benchmarks.citynav.run.config import POLICIES, RunConfig
from benchmarks.citynav.run.replay import synthesize_compliant_trajectory
from benchmarks.citynav.scoring import classify_referent, score_goal_prediction_citynav_native
from worlds.llm.http import episode_usage as _episode_usage
from worlds.perception.concepts import ReasonerUnionConceptProvider
from worlds.perception.geolocate import TileFrame
from worlds.perception.observation import crop_observation
from worlds.perception.ortho.detection_stamping import (
    project_and_stamp_ortho_detections,
)
from worlds.perception.sam.detect_client import SamDetectClient, set_color_palette
from worlds.perception.sensor_spec import SensorSpec, resolve_sensor
from worlds.search import (
    CompileTurnResult,
    SearchLoop,
    SearchLoopConfig,
    SearchSnapshot,
    WorldsCompiler,
)
from worlds.search.feature_tour import FeatureTour, apply_judge_extension
from worlds.search.reasoning.errors import (
    BlockAssetError,
    CompileInfraError,
    is_cuda_oom,
    is_infra_fault,
    is_transient_infra,
)
from worlds.sws import GridDomain, LabelMask, WorldState
from worlds.sws.graph import attach_mask_cache, load_graph
from worlds.sws.graph.mask_cache import load_mask_cache
from worlds.sws.graph.model import ObjectGraph
from worlds.sws.scene import load_scene

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# The episode's harness state
# ---------------------------------------------------------------------------


@dataclass
class EpisodeState:
    """Episode-level harness state: pose, visit history, bookkeeping, and a
    reference to the prior graph.

    The Reasoners, the Examiner's archive, the Judge's commit and the rest of
    the method's state live on the ``SearchLoop``; the runner mirrors a frozen
    ``SearchSnapshot`` onto ``belief_snapshot`` so the post-episode scoring
    can read the commit through one indirection.
    """

    pose_xy: tuple[float, float]
    altitude_m: float
    graph: ObjectGraph  # frozen prior graph (prebaked OSM)
    visited_xy: list[tuple[float, float]] = field(default_factory=list)
    step_idx: int = 0
    heading_deg: float = 0.0  # 0 = facing north (+y); derived from motion vector.
    # Camera spec resolved from cfg.sensor at episode start; its
    # ``description`` is patched into the reasoner/scout system prompts.
    sensor_spec: SensorSpec | None = None
    # Mirror of ``SearchLoop.snapshot()`` written each step. Scoring
    # reads autonomy state through this field.
    belief_snapshot: SearchSnapshot | None = None

    def record_visit(self) -> None:
        self.visited_xy.append(self.pose_xy)


def _write_pre_flight_health(workdir: Path | None, payload: dict) -> None:
    if workdir is None:
        return
    try:
        workdir.mkdir(parents=True, exist_ok=True)
        target = workdir / "pre_flight_health.json"
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2))
        os.replace(tmp, target)
    except OSError as exc:
        log.warning("pre_flight_health.json write failed: %s", exc)


# ---------------------------------------------------------------------------
# Block state caching
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WorldBounds:
    """Axis-aligned world extent for the tile, metres."""

    x_min: float
    y_min: float
    x_max: float
    y_max: float


@dataclass
class BlockAssets:
    """Prebaked state shared across episodes on the same block."""

    map_name: str
    bounds: WorldBounds
    cell_size_m: float
    scene: list[LabelMask]
    grid_shape: tuple[int, int]
    base_features: dict  # Prebaked features dict, loaded once per block.


def _assert_descriptions_wall(features: object, source_path: str) -> None:
    """CityRefer descriptions-wall regression guard. Walks the loaded
    features dict (the LLM-bound catalogue) and aborts loudly if any
    nested entry carries a ``description`` or ``descriptions`` field.

    The per-episode operator instruction is one item of the CityRefer
    object's NL description list. If the bake (or any upstream change)
    ever surfaces ``descriptions`` into the LLM-bound catalogue, the
    ranker can string-match the instruction back to the catalogue node
    that contains it and recover ground-truth position at rank 0 --
    silently flipping SR toward ~100% via label leak. The load-bearing
    wall is the bake (``benchmarks/citynav/bake_osm_tiles.py`` writes OSM rows,
    which carry no description); this is a defence-in-depth assertion that
    catches a regression at load time, before any LLM call. Ground-truth
    labels stay out of the agent loop.
    """

    def _walk(obj: object, path: str) -> None:
        if isinstance(obj, dict):
            for key, val in obj.items():
                if key in ("description", "descriptions"):
                    raise RuntimeError(
                        f"CityRefer descriptions-wall REGRESSION at "
                        f"{source_path}{path}: field {key!r} reached the "
                        f"LLM-bound features catalogue. This is a "
                        f"ground-truth label leak (the agent's per-episode "
                        f"instruction is one item of this list; the ranker "
                        f"would recover GT position by string-match). "
                        f"Re-bake with bake_osm_tiles.py; do NOT rely on "
                        f"the runtime denylist alone."
                    )
                _walk(val, f"{path}/{key}")
        elif isinstance(obj, list):
            for i, val in enumerate(obj):
                _walk(val, f"{path}[{i}]")

    _walk(features, "")


def load_block_assets(map_name: str, cell_size_m: float) -> BlockAssets:
    """A baked block's meta, scene and features (the agent-facing catalogue,
    walled against CityRefer descriptions), loaded once per episode.

    The bake's own ``cell_size_m`` wins over the config's. A missing sidecar
    raises ``FileNotFoundError`` naming the bake to run; the runner and a
    flight's harness both load a block through here.
    """
    stem = tile_stem(map_name)
    meta_path = Path(f"{stem}_meta.json")
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Missing {meta_path}. Run benchmarks.citynav.bake_osm_tiles for this block first."
        )
    meta = json.loads(meta_path.read_text())
    bounds = WorldBounds(
        x_min=meta["bounds"]["x_min"],
        y_min=meta["bounds"]["y_min"],
        x_max=meta["bounds"]["x_max"],
        y_max=meta["bounds"]["y_max"],
    )
    H, W = meta["grid_shape"]
    grid_shape = (int(H), int(W))

    # The tile's baked cell_size_m is authoritative; bounds + grid_shape
    # in the meta are computed against it, so any cfg-supplied value that
    # disagrees is a bug (would scale cell→world by the wrong factor and
    # send the planner off-tile). Prefer meta; fall back to the cfg arg
    # only when meta is missing the field (older bakes).
    meta_cell_size = meta.get("cell_size_m")
    if meta_cell_size is not None:
        meta_cell_size = float(meta_cell_size)
        if abs(meta_cell_size - cell_size_m) > 1e-6:
            log.warning(
                "  %s: meta cell_size_m=%.3f overrides cfg cell_size_m=%.3f",
                map_name,
                meta_cell_size,
                cell_size_m,
            )
        cell_size_m = meta_cell_size

    scene_path = Path(f"{stem}_scene.npz")
    if not scene_path.exists():
        raise FileNotFoundError(
            f"Missing {scene_path}. Run benchmarks.citynav.bake_osm_tiles for this block first."
        )
    scene, loaded_shape = load_scene(scene_path)
    if loaded_shape != grid_shape:
        grid_shape = loaded_shape

    feat_path = Path(f"{stem}_features.json")
    if not feat_path.exists():
        raise FileNotFoundError(
            f"Missing {feat_path}. Run benchmarks.citynav.bake_osm_tiles for this block first."
        )
    base_features = json.loads(feat_path.read_text())
    _assert_descriptions_wall(base_features, str(feat_path))

    return BlockAssets(
        map_name=map_name,
        bounds=bounds,
        cell_size_m=cell_size_m,
        scene=scene,
        grid_shape=grid_shape,
        base_features=base_features,
    )


#: What a corrupt or missing block file raises as it loads: a file that is
#: not there or not readable, an archive cut short, a JSON sidecar cut short.
_BLOCK_ASSET_FAULTS = (OSError, EOFError, zipfile.BadZipFile, json.JSONDecodeError)


def block_asset_problems(
    map_name: str, cell_size_m: float, *, reads_mask_cache: bool
) -> list[str]:
    """What an episode on ``map_name`` would fail to load, one line per
    piece; empty when the block is complete.

    The pieces are the ones an episode reads: the meta, scene and features
    (``load_block_assets``), the graph, the mask-cache sidecar the bake
    ships beside it when the config reads it (``reads_mask_cache``), and the
    two ortho rasters the observation is cropped from. Each is opened, not
    only found, so a truncated file is named too. A sidecar that opens but
    no longer matches the graph is no problem: the episode rebuilds it.
    """
    from PIL import Image

    # Lifts PIL's pixel ceiling for the baked orthos, as every reader does.
    import worlds.perception.ortho.camera_model  # noqa: F401
    import rasterio

    problems: list[str] = []
    stem = tile_stem(map_name)
    try:
        load_block_assets(map_name, cell_size_m)
    except Exception as exc:  # a probe: every failure is reported, none swallowed
        problems.append(f"{map_name}: meta/scene/features: {exc}")
    try:
        load_graph(stem)
    except Exception as exc:  # a probe
        problems.append(f"{map_name}: graph: {exc}")
    if reads_mask_cache:
        try:
            with np.load(f"{stem}_mask_cache.npz", allow_pickle=True) as sidecar:
                sidecar.files
        except Exception as exc:  # a probe
            problems.append(f"{map_name}: mask cache: {exc}")
    rgbd = rgbd_dir()
    try:
        with Image.open(rgbd / f"{map_name}.png") as im:
            im.size
    except Exception as exc:  # a probe
        problems.append(f"{map_name}: raster {map_name}.png: {exc}")
    try:
        with rasterio.open(rgbd / f"{map_name}.tif") as src:
            src.bounds
    except Exception as exc:  # a probe
        problems.append(f"{map_name}: raster {map_name}.tif: {exc}")
    return problems


# ---------------------------------------------------------------------------
# Perception factory
# ---------------------------------------------------------------------------


def make_perception(cfg: RunConfig) -> SamDetectClient:
    """Build the SAM 3.1 detect client for this run.

    ``cfg.sam`` is the YAML block verbatim, minus ``color_palette``, which
    names a module-global calibration rather than a per-client field: the
    detection path and the prior-percept enrichment path both read the
    active palette, so it is activated here for the process.

    The reasoners drive SAM 3.1's class set: the runner pushes the
    canonicalized concept union of every reasoner into the client's
    ``ReasonerUnionConceptProvider`` after the pre-flight compile. The
    provider returns an empty list before then, and ``detect``
    short-circuits on empty concepts, so a frame in that cold-start window
    produces no detections.
    """
    sam_kwargs = dict(cfg.sam)
    set_color_palette(sam_kwargs.pop("color_palette", None))
    return SamDetectClient(
        concept_provider=ReasonerUnionConceptProvider(),
        **sam_kwargs,
    )


# ---------------------------------------------------------------------------
# The sweep
# ---------------------------------------------------------------------------


#: Where a stop's wall goes, in the order the sweep spends it. One log line
#: per stop names each, and the episode row carries the sums under
#: ``metrics.phase_s`` so the speed table can say which phase the wall is.
_STOP_PHASES: tuple[str, ...] = ("render", "segment", "project", "fold", "examine")


def _compliant_parallel_sweep(
    *,
    cfg: RunConfig,
    state: "EpisodeState",
    assets: "BlockAssets",
    episode: "CityNavEpisode",
    tile_frame,
    perception,
    search_loop,
    feature_tour: "FeatureTour",
) -> tuple[dict[str, float], int]:
    """Phase A-D parallel COMPUTE sweep over the precomputed tour.

    Phase A renders, segments and folds into the graph one nadir frame
    per stop, serially. Phases B and C then grade each stop (its Examiner,
    the graph's checks, every Reasoner's round), and the stops reach the
    reasoners in TOUR order; the prep/round primitives only overwrite
    ``reasoner_candidates`` so the parallel rounds don't race. Phase D
    calls ``judge_tour_end`` to produce the commit (on
    ``state.belief_snapshot.confirmed_target_xy``).

    Compute only: no trajectory is recorded here. The caller runs
    ``synthesize_compliant_trajectory`` afterward to replay the
    determined immutable tour + committed descent as a deterministic
    discrete 6-action flight. Returns the per-episode phase sums
    (``_STOP_PHASES`` -> seconds) and the count of stop results discarded
    because they were in flight when a stop round's deadline fired.
    """
    import concurrent.futures as _cf

    workdir_env = os.environ.get("SEARCH_COMPILE_WORKDIR")
    sweep_t0 = time.perf_counter()
    # Per-stop phase seconds, keyed by tour cursor. The phases are batched
    # across stops (A2 renders every stop, then A3 segments every stop),
    # so each is a named accumulator rather than a mark on one clock.
    phase_by_stop: dict[int, dict[str, float]] = {}

    def _spent(cursor: int, phase: str, t0: float) -> None:
        acc = phase_by_stop.setdefault(cursor, dict.fromkeys(_STOP_PHASES, 0.0))
        acc[phase] += time.perf_counter() - t0

    from worlds.perception.ortho.ground_level import GROUND_LEVEL as _GL

    _ground_z = float(_GL.get(episode.map_name, 0.0))

    import urllib.error as _urllib_error

    try:
        import requests as _requests  # type: ignore[import-not-found]

        _RenderHTTPError = (_urllib_error.HTTPError, _requests.HTTPError)
    except ImportError:
        _RenderHTTPError = (_urllib_error.HTTPError,)

    # Outer extension loop. Round 0 walks the original pre-flight tour.
    # When the cross-reasoner judge emits ``request_second_pass``,
    # ``apply_judge_extension`` appends new viewpoints to
    # ``feature_tour.viewpoints``; the next round runs Phase A→D over the
    # appended slice only. Per-rid reasoner transcripts persist on the
    # engine across rounds, so accumulated evidence carries forward
    # without re-feeding old stops (the per-stop idempotency guard on
    # ``advance_at_stop_reasoner_for_rid`` makes that a silent no-op anyway).
    # The judge's own counter at
    # ``search_loop._State.judge_extension_count`` is the hard cap:
    # once it reaches ``cfg.judge_max_extensions`` the next call's
    # xgrammar schema swaps to ``submit_final_target`` only and the
    # loop exits via the commit branch. The post-loop forced-commit
    # safety net later in the step-loop block stays as the catch-all
    # when no commit fires in-loop.
    viewpoints_consumed = 0
    frame_counter = 0
    round_idx = 0
    late_results = 0
    while True:
        round_t0 = time.perf_counter()
        # Round 0 is the whole tour, which the pre-flight gate guarantees is
        # not empty; every later round is the stops an extension appended.
        new_vp_slice = list(
            enumerate(
                feature_tour.viewpoints[viewpoints_consumed:],
                start=viewpoints_consumed,
            )
        )

        # A1 collect: walk the new tour slice, one nadir frame per stop,
        # and set the per-frame state. No render, no detect, no fold in
        # this pass; render and SAM run in A2/A3 against the triple list.
        triples: list[dict] = []
        for cursor, vp in new_vp_slice:
            feature_tour.cursor = int(cursor)
            new_xy = (float(vp.xy[0]), float(vp.xy[1]))
            if vp.altitude_m is not None:
                new_alt = float(vp.altitude_m)
            else:
                # Keep an unresolved stop at the held altitude (the
                # upstream band / the AGL cruise).
                new_alt = float(state.altitude_m)
            new_alt = float(
                min(max(new_alt, _ground_z + 1.0), float(cfg.altitude_cap_m))
            )
            new_heading = (
                float(vp.heading_deg)
                if vp.heading_deg is not None
                else float(state.heading_deg)
            )
            # The stop keeps the pose its frame is rendered from, so the
            # Examiner's prep and the replay read that pose, a Judge's
            # appended stop (which names none) included.
            feature_tour.viewpoints[cursor] = dataclasses.replace(
                vp, altitude_m=new_alt, heading_deg=new_heading
            )
            # The sweep records no trajectory: synthesize_compliant_trajectory
            # rebuilds visited_xy from a deterministic discrete-action replay
            # after the sweep.
            state.pose_xy = new_xy
            state.altitude_m = new_alt
            state.heading_deg = new_heading

            triples.append(
                {
                    "cursor": cursor,
                    "pose_xy": new_xy,
                    "altitude_m": new_alt,
                    "yaw_deg": new_heading,
                    "step_idx": frame_counter,
                }
            )
            frame_counter += 1

        # A2 render: the ortho crop is local cv2 over a shared mmap of the
        # block's filled ortho (no render server), one crop per stop frame.
        # Every frame renders north-up (yaw 0); the triple's own heading
        # stays on the pose, so the replay is unaffected.
        t_render_start = time.perf_counter()
        obs_list: list = []
        for t in triples:
            t0 = time.perf_counter()
            try:
                obs = crop_observation(
                    t["pose_xy"],
                    altitude_m=t["altitude_m"],
                    rgbd_dir=rgbd_dir(),
                    map_name=episode.map_name,
                    rgb_upscale_px=cfg.rgb_upscale_px,
                )
            except _BLOCK_ASSET_FAULTS as exc:
                raise BlockAssetError(f"{episode.map_name}: ortho: {exc}") from exc
            obs_list.append(obs)
            _spent(int(t["cursor"]), "render", t0)
        for obs in obs_list:
            if obs is not None:
                obs.tile = tile_frame
        t_render = time.perf_counter() - t_render_start
        log.info(
            "phase_a round=%d: ortho render n=%d wall=%.2fs",
            round_idx,
            len(triples),
            t_render,
        )

        # A3 SAM (sequential): one ``/segment`` call per frame. The client
        # fans the frame's SAHI tiles out across replicas inside that call,
        # so a frame already saturates the perception plane; batching frames
        # on top would only add encoder VRAM pressure.
        t_detect_start = time.perf_counter()
        # Frames in this sweep are disjoint (different cursor positions,
        # different anchor targets, often far apart in teleport mode), so
        # ``detect()`` is stateless ``/segment``: no session, no
        # cross-worker contention on the SAM server. Object identity
        # across frames comes from the world-space tracker.
        detections_per_frame: list[list] = []
        for obs, t in zip(obs_list, triples):
            t0 = time.perf_counter()
            detections_per_frame.append(
                perception.detect(
                    obs, t["pose_xy"], instruction_hint=episode.description
                )
            )
            _spent(int(t["cursor"]), "segment", t0)
        t_detect = time.perf_counter() - t_detect_start
        n_det_total = sum(len(d) for d in detections_per_frame)
        log.info(
            "phase_a round=%d: sequential detect n=%d wall=%.2fs total_dets=%d",
            round_idx,
            len(obs_list),
            t_detect,
            n_det_total,
        )

        # A4 per-frame fold: project masks, run search_loop.update_perception,
        # and append to ``captured``. This pass mutates _State and the
        # runtime graph in order, so it stays sequential.
        captured: list[dict] = []
        for triple, obs, detections in zip(triples, obs_list, detections_per_frame):
            step_idx = int(triple["step_idx"])
            state.step_idx = step_idx
            state.pose_xy = triple["pose_xy"]
            state.altitude_m = triple["altitude_m"]
            state.heading_deg = triple["yaw_deg"]

            tracked_projections: dict[int, object] = {}
            if obs is not None and obs.ortho_view_corners_xy is not None:
                t0 = time.perf_counter()
                tracked_projections = project_and_stamp_ortho_detections(
                    detections,
                    view_corners_xy=obs.ortho_view_corners_xy,
                    rgb=obs.rgb,
                    tile=tile_frame,
                )
                _spent(int(triple["cursor"]), "project", t0)

            sensor_frames_rgb = (
                [np.asarray(obs.rgb)]
                if obs is not None and obs.rgb is not None
                else None
            )
            # Only the fold and the stop's recorded perception matter
            # here; the step's detections it returns go unread.
            t0 = time.perf_counter()
            search_loop.update_perception(
                step_idx=step_idx,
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
            _spent(int(triple["cursor"]), "fold", t0)
            state.belief_snapshot = search_loop.snapshot()

            # The round log counts the frames with detections.
            captured.append(
                {
                    "cursor": triple["cursor"],
                    "detections": list(detections),
                }
            )

        phase_a_s = time.perf_counter() - round_t0
        log.info(
            "quick-parallel Phase A round=%d done: %d frames over %d stops in %.1fs",
            round_idx,
            len(captured),
            len(new_vp_slice),
            phase_a_s,
        )

        # Each stop is graded against the frame Phase A perceived it under.
        frame_of_cursor = {int(t["cursor"]): int(t["step_idx"]) for t in triples}

        # ---- Phase B+C: the stops' grading, pipelined ----
        # PRODUCER (single thread): preps each stop in tour order (the
        # Examiner on the stop's marked views, the graph's checks). Prep is
        # serialised HERE by being single-threaded, so ExaminerMemory /
        # cross_pollinate_records stay cumulative with no race. It appends
        # the immutable StopPrep to ``ready`` as each lands.
        # CONSUMERS (one thread per alive rid): consume ``ready`` BY INDEX,
        # so every reasoner sees the SAME sequence of stops, each the moment
        # its prep lands. Each per-rid Reasoner chain stays strictly
        # sequential (its persistent-transcript invariant).
        # THE DEADLINE closes the round: it sets the round's cancel event,
        # which every call the round makes watches, so a call in flight is
        # cancelled on the wire and a prep or Reasoner round still running
        # writes nothing to the loop's state. The finalize and the Judge read
        # what had landed when it fired; a result in flight then is discarded
        # and counted in ``late_results``. A worker that raises closes the
        # round the same way, and its exception is the episode's.
        phase_bc_t0 = time.perf_counter()
        import threading as _threading

        alive_rids = sorted(search_loop.state.reasoner_alive_rids or set())

        # The round's cancel event, handed to every prep and Reasoner
        # round with its work, so one that starts after the round closed
        # finds it closed.
        round_cancel = _threading.Event()
        ready: list[Any] = []  # StopPrep, completion order
        produced_cursors: list[int] = []
        results: dict[tuple[str, int], tuple[Any, str | None]] = {}
        # Guards ``ready``, ``results``, ``in_flight`` and the closure.
        cv = _threading.Condition()
        producer_done = [False]
        closed = [False]
        in_flight: set[tuple[str, int]] = set()

        def _produce_stop(c: int) -> None:
            vp_l = feature_tour.viewpoints[c]
            key = (str(vp_l.fid), -1)
            with cv:
                if closed[0]:
                    return
                in_flight.add(key)
            t0 = time.perf_counter()
            try:
                prep = search_loop.advance_at_stop_prep(
                    stop_id=str(vp_l.fid),
                    pose_xy=(float(vp_l.xy[0]), float(vp_l.xy[1])),
                    alt_m=float(vp_l.altitude_m),
                    heading_deg=float(vp_l.heading_deg),
                    observations=list(vp_l.observations),
                    step_idx=int(c),
                    frame_idx=frame_of_cursor[int(c)],
                    operator_intel=episode.description,
                    cancel_event=round_cancel,
                )
            finally:
                _spent(c, "examine", t0)
                log.info(
                    "stop=%s %s",
                    vp_l.fid,
                    " ".join(
                        f"{k}={v:.2f}" for k, v in phase_by_stop[c].items()
                    ),
                )
            with cv:
                in_flight.discard(key)
                if closed[0]:
                    return
                ready.append(prep)
                produced_cursors.append(c)
                cv.notify_all()

        def _producer() -> None:
            try:
                for c in sorted(frame_of_cursor):
                    _produce_stop(c)
            finally:
                # A producer that raised produces no more; the consumers
                # drain what landed and stop waiting.
                with cv:
                    producer_done[0] = True
                    cv.notify_all()

        def _consumer(rid: int) -> None:
            i = 0
            while True:
                with cv:
                    while i >= len(ready) and not producer_done[0]:
                        cv.wait()
                    if closed[0] or (i >= len(ready) and producer_done[0]):
                        return
                    prep = ready[i]
                    in_flight.add((prep.stop_id, rid))
                reply, packet = search_loop.advance_at_stop_reasoner_for_rid(
                    rid=rid, prep_record=prep, cancel_event=round_cancel
                )
                with cv:
                    in_flight.discard((prep.stop_id, rid))
                    if closed[0]:
                        return
                    if not (reply is None and packet is None):
                        results[(prep.stop_id, rid)] = (reply, packet)
                i += 1

        ex_bc = _cf.ThreadPoolExecutor(
            max_workers=1 + max(1, len(alive_rids)),
            thread_name_prefix="quick-par-bc",
        )
        try:
            prod_fut = ex_bc.submit(_producer)
            cons_futs = [ex_bc.submit(_consumer, h) for h in alive_rids]
            all_futs = [prod_fut, *cons_futs]
            done, not_done = _cf.wait(
                all_futs,
                timeout=float(cfg.stop_round_deadline_s),
                return_when=_cf.FIRST_EXCEPTION,
            )
            raised = next((f.exception() for f in done if f.exception() is not None), None)
            # Close the round and read what landed. Waking any consumer
            # parked on cv lets it observe the closure and exit rather
            # than block forever. The round's calls are cancelled under
            # cv, so no result lands between the two closures.
            with cv:
                round_cancel.set()
                closed[0] = True
                producer_done[0] = True
                cv.notify_all()
                landed_stops = list(ready)
                landed_results = dict(results)
                round_late = len(in_flight)
            late_results += round_late
            if raised is not None:
                # A worker's exception is the episode's: the round is
                # closed and its stragglers cancelled before it leaves.
                raise raised
            if not_done:
                log.warning(
                    "greedy B+C: %d workers did not finish within %.0fs; "
                    "proceeding with %d produced stops, discarding %d "
                    "result(s) in flight",
                    len(not_done),
                    float(cfg.stop_round_deadline_s),
                    len(landed_stops),
                    round_late,
                )
                for fut in not_done:
                    fut.cancel()
        finally:
            ex_bc.shutdown(wait=False, cancel_futures=True)

        n_with_dets = sum(1 for f in captured if (f.get("detections") or []))
        log.info(
            "greedy C round=%d done: %d stops produced, %d reasoners, "
            "%d frames in %.1fs (hyp_concurrent=%d, "
            "frames_with_detections=%d/%d, feed_order=%s)",
            round_idx,
            len(landed_stops),
            len(alive_rids),
            len(captured),
            time.perf_counter() - phase_bc_t0,
            max(1, len(alive_rids)),
            n_with_dets,
            len(captured),
            produced_cursors,
        )
        if n_with_dets == 0 and captured:
            log.warning(
                "every stop frame had n_det=0: SAM matched no concept to "
                "any scene on this tour, so the Judge sees reasoner "
                "record_evidence only. Check the concept union "
                "against what SAM can segment in this tile."
            )

        # End-of-tour finalize: once per produced stop, in completion
        # order. Folds per-rid replies + bumps stop_round_seq.
        for prep in landed_stops:
            sid = prep.stop_id
            replies_by_rid: dict[int, Any] = {}
            packets_by_rid: dict[int, str] = {}
            for rid in alive_rids:
                cell = landed_results.get((sid, rid))
                if cell is None:
                    continue
                reply, packet = cell
                if packet is not None:
                    packets_by_rid[rid] = packet
                if reply is not None:
                    replies_by_rid[rid] = reply
            search_loop.advance_at_stop_finalize(
                prep_record=prep,
                alive_h=alive_rids,
                replies_by_rid=replies_by_rid,
                packets_by_rid=packets_by_rid,
                workdir=workdir_env,
            )

        phase_d_t0 = time.perf_counter()
        decision = search_loop.judge_tour_end(
            operator_intel=episode.description,
            workdir=workdir_env,
        )
        phase_d_s = time.perf_counter() - phase_d_t0

        if decision is None:
            log.warning(
                "quick-parallel Phase D round=%d: judge_tour_end returned "
                "None (%.1fs); falling through to post-loop forced commit",
                round_idx,
                phase_d_s,
            )
            break

        terminal = str(decision.get("terminal") or "").strip()
        if terminal in ("submit_final_target", "already_committed"):
            state.belief_snapshot = search_loop.snapshot()
            snap_force = state.belief_snapshot
            if snap_force is not None and snap_force.confirmed_target_xy is not None:
                # Phase D only produces the commit. The committed
                # confirmed_target_xy lives on state.belief_snapshot;
                # synthesize_compliant_trajectory reads it and flies the
                # discrete descent to it. No pose pin / no force-terminate.
                log.info(
                    "quick-parallel Phase D round=%d commit (%s): fid=%s "
                    "centroid=%s (%.1fs)",
                    round_idx,
                    terminal,
                    getattr(snap_force, "locked_detection_id", "?"),
                    snap_force.confirmed_target_xy,
                    phase_d_s,
                )
            else:
                log.warning(
                    "quick-parallel Phase D round=%d: %s returned but "
                    "confirmed_target_xy is unset (%.1fs)",
                    round_idx,
                    terminal,
                    phase_d_s,
                )
            break

        if terminal != "request_second_pass":
            log.warning(
                "quick-parallel Phase D round=%d: unrecognised terminal %r; "
                "falling through to post-loop forced commit",
                round_idx,
                terminal,
            )
            break

        # request_second_pass: append new stops and loop. Infra exceptions
        # from apply_judge_extension (CUDA OOM, pose / ingest server
        # outage, transient transport) propagate by design so the episode
        # is correctly re-queued by the bench infra-fault handler.
        pre_ext_len = len(feature_tour.viewpoints)
        ext_xy = apply_judge_extension(
            search_loop=search_loop,
            feature_tour=feature_tour,
            viewpoints=decision.get("viewpoints_to_revisit") or [],
            bounds_tuple=(
                float(assets.bounds.x_min),
                float(assets.bounds.y_min),
                float(assets.bounds.x_max),
                float(assets.bounds.y_max),
            ),
            cell_size_m=float(assets.cell_size_m),
        )
        if ext_xy is None or len(feature_tour.viewpoints) <= pre_ext_len:
            # judge_tour_end returns a request only over objects the graph
            # places, and answers one that places none with its forced pass.
            raise RuntimeError(
                f"round {round_idx}: a request_second_pass added no stop "
                f"({decision.get('viewpoints_to_revisit')!r})"
            )
        log.info(
            "quick-parallel round=%d: request_second_pass added %d viewpoints "
            "(tour now %d total)",
            round_idx,
            len(feature_tour.viewpoints) - pre_ext_len,
            len(feature_tour.viewpoints),
        )
        viewpoints_consumed = pre_ext_len
        round_idx += 1

    phase_s = {
        k: round(sum(acc[k] for acc in phase_by_stop.values()), 3)
        for k in _STOP_PHASES
    }
    log.info(
        "quick-parallel: total sweep %.1fs over %d round(s); %d frames; %s",
        time.perf_counter() - sweep_t0,
        round_idx + 1,
        frame_counter,
        " ".join(f"{k}={v:.2f}" for k, v in phase_s.items()),
    )
    return phase_s, late_results


def _build_provisional_rec(
    *,
    episode: CityNavEpisode,
    cfg: RunConfig,
    feature_tour: "FeatureTour",
    start_xy: tuple[float, float],
) -> dict:
    """The pre-flight floor: a row written before takeoff, never scored.

    The runner lands it as the attempt's ``episode.json`` under ``status:
    flying`` (``episode_runner.run_episode``), so an attempt killed
    mid-flight (a Slurm cgroup SIGKILL) leaves its pre-flight plan on disk
    instead of nothing; the landed row overwrites it, and no reader scores a
    ``flying`` row. ``pred_xy`` is the tour's first stop, else the start
    pose. The row carries ``provisional: true``.
    """
    binding_xy: tuple[float, float] = (float(start_xy[0]), float(start_xy[1]))
    if feature_tour.viewpoints:
        vp0 = feature_tour.viewpoints[0]
        binding_xy = (float(vp0.xy[0]), float(vp0.xy[1]))

    scores = score_goal_prediction_citynav_native(
        final_pos_xy=binding_xy,
        pred_xy=binding_xy,
        target_xy=episode.target_xy,
        pos_trajectory=[(float(start_xy[0]), float(start_xy[1])), binding_xy],
        pred_trajectory=[binding_xy],
        success_dist_m=cfg.success_radius_m,
    )
    scores["referent_bucket"] = classify_referent(episode.description)
    scores["steps_taken"] = 0
    scores["compile_s"] = 0.0
    scores["phase_s"] = dict.fromkeys(_STOP_PHASES, 0.0)
    scores["detected_nodes"] = 0
    scores["commit_step"] = None
    scores["commit_fired"] = False
    return {
        "episode_id": episode.episode_id,
        "map_name": episode.map_name,
        "description": episode.description,
        "start_xy": list(episode.start_xy),
        "target_xy": list(episode.target_xy),
        "pred_xy": list(binding_xy),
        "final_pos_xy": list(binding_xy),
        "visited_xy": [],
        "provisional": True,
        "metrics": scores,
        "llm_usage": _episode_usage(),
    }





# ---------------------------------------------------------------------------
# Per-episode driver
# ---------------------------------------------------------------------------


def _sample_start_altitude(cfg: RunConfig, episode: CityNavEpisode) -> tuple[float, float]:
    """The episode's start altitude and the block's ground datum.

    One function for every method the seam runs, so a baseline flies the
    same seeded 100-150 m band the headline arm does; the manifest's
    comparability class stands on it.
    """
    # Start altitude: CityNav's 100-150 m band (Lee et al., arXiv
    # 2406.14240, §3.2), sampled per episode, deterministic (seeded by
    # episode_id) so a run is reproducible and parallel-safe. The block's
    # upstream ground datum is threaded to the viewpoint picker so it sizes
    # the view square from the same scalar the crop uses
    # (``side = 2 * (alt - ground)``) instead of any per-object height prior.
    import hashlib as _hashlib

    from worlds.perception.ortho.ground_level import (
        GROUND_LEVEL as _GROUND_LEVEL,
    )

    lo_m, hi_m = (
        float(cfg.start_altitude_band_m[0]),
        float(cfg.start_altitude_band_m[1]),
    )
    _seed = int(
        _hashlib.sha256(str(episode.episode_id).encode()).hexdigest()[:16], 16
    )
    _frac = _seed / float(0xFFFFFFFFFFFFFFFF)
    start_alt_m = lo_m + _frac * (hi_m - lo_m)
    _ground = float(_GROUND_LEVEL.get(episode.map_name, 0.0))
    ortho_ground_z_m = _ground
    start_alt_m = float(
        min(max(start_alt_m, _ground + 1.0), float(cfg.altitude_cap_m))
    )
    log.info(
        "  ortho start altitude: %.2f m (band [%.0f, %.0f], "
        "ground=%.2f, cap=%.0f, episode=%s)",
        start_alt_m,
        lo_m,
        hi_m,
        _ground,
        float(cfg.altitude_cap_m),
        episode.episode_id,
    )
    # The sensor the episode flew, in one line: a log with no sensor line
    # is a run whose frames nobody can reconstruct.
    log.info(
        "  ortho sensor: model_input=%s px sensor=%s",
        cfg.rgb_upscale_px,
        cfg.sensor,
    )
    return start_alt_m, ortho_ground_z_m


def finish_episode(
    *,
    cfg: RunConfig,
    episode: CityNavEpisode,
    state: EpisodeState,
    steps_taken: int,
    phase_s: dict,
    compile_s: float,
) -> dict:
    """Score the flown episode and build its row.

    Shared by every method the seam runs: the replay pose, the commit, the
    ring, and the row keys are the harness's, so a baseline's row is the
    headline arm's row with a different policy behind it.
    """
    snap = state.belief_snapshot
    target_xy_world = (float(episode.target_xy[0]), float(episode.target_xy[1]))
    visited_dists = [
        math.hypot(float(p[0]) - target_xy_world[0], float(p[1]) - target_xy_world[1])
        for p in state.visited_xy
    ]
    min_dist_to_target = min(visited_dists) if visited_dists else float("inf")
    frames_within_R20 = sum(1 for d in visited_dists if d <= 20.0)
    frames_within_R200 = sum(1 for d in visited_dists if d <= 200.0)
    commit_step_for_log = snap.lock_step if snap is not None else None
    log.info(
        "EPISODE-END SA: episode=%s commit_step=%s commit_pose=%s "
        "min_dist_to_target=%.1fm frames_within_R20=%d frames_within_R200=%d "
        "frames_total=%d",
        episode.episode_id,
        str(commit_step_for_log),
        str((round(state.pose_xy[0], 1), round(state.pose_xy[1], 1)))
        if commit_step_for_log is not None
        else "None",
        min_dist_to_target,
        frames_within_R20,
        frames_within_R200,
        len(visited_dists),
    )

    # CityNav-compliant: pred_xy is the drone's actual pose at the
    # ``stop`` action, wherever the discrete-action trajectory
    # (compliant-parallel synthesis) physically left the drone. Success
    # is measured at the agent's stop pose exactly as the CityNav paper
    # specifies.
    pred_xy = state.pose_xy

    # CityNav's *_pred_to_goal family scores the model's PREDICTED GOAL =
    # the committed target (snap.confirmed_target_xy), distinct from the
    # drone's final stop pose (``pred_xy`` above). The record carries both:
    # ``pred_xy`` is the commit and ``final_pos_xy`` is the stop pose, so
    # dist(record.pred_xy, target) == metrics.ne_pred_to_goal holds.
    final_pos_xy = pred_xy
    _pred_goal_xy = (
        (float(snap.confirmed_target_xy[0]), float(snap.confirmed_target_xy[1]))
        if snap is not None and snap.confirmed_target_xy is not None
        else final_pos_xy
    )

    agent_traj = [(float(p[0]), float(p[1])) for p in state.visited_xy]
    # Upstream gsamllavanav/evaluate.py parity: 2D NE/SR/OSR with both
    # pos_to_goal (final agent pose) and pred_to_goal (committed predicted
    # target) families; no SPL upstream.
    scores = score_goal_prediction_citynav_native(
        final_pos_xy=final_pos_xy,
        pred_xy=_pred_goal_xy,
        target_xy=episode.target_xy,
        pos_trajectory=agent_traj,
        pred_trajectory=[_pred_goal_xy],
        success_dist_m=cfg.success_radius_m,
    )
    # The record's pred_xy is the committed target (the predicted goal
    # ne_pred/sr_pred are scored from), not the stop pose.
    record_pred_xy = _pred_goal_xy
    _ne_pred = scores.get("ne_pred_to_goal")
    if _ne_pred is not None:
        _inv = math.hypot(
            record_pred_xy[0] - episode.target_xy[0],
            record_pred_xy[1] - episode.target_xy[1],
        )
        if abs(_inv - _ne_pred) > 0.5:
            log.error(
                "pred_xy invariant violated for %s: "
                "dist(pred_xy,target)=%.2f != ne_pred_to_goal=%.2f",
                episode.episode_id,
                _inv,
                _ne_pred,
            )
    scores["referent_bucket"] = classify_referent(episode.description)
    scores["steps_taken"] = steps_taken
    scores["compile_s"] = round(compile_s, 2)
    scores["phase_s"] = phase_s
    scores["detected_nodes"] = sum(
        1 for n in state.graph.nodes.values() if n.provenance == "detected"
    )
    # commit_step: the policy's own step at its commit (a baseline's; the
    # engine commits after its sweep, at step 0).
    scores["commit_step"] = snap.lock_step if snap is not None else None
    scores["commit_fired"] = bool(snap is not None and snap.lock_step is not None)
    scores["min_dist_to_target_m"] = round(min_dist_to_target, 1)
    scores["frames_within_R20"] = frames_within_R20
    scores["frames_within_R200"] = frames_within_R200

    rec: dict[str, Any] = {
        "episode_id": episode.episode_id,
        "map_name": episode.map_name,
        "description": episode.description,
        "start_xy": list(episode.start_xy),
        "target_xy": list(episode.target_xy),
        "pred_xy": list(record_pred_xy),
        "final_pos_xy": list(final_pos_xy),
        "visited_xy": [list(p) for p in state.visited_xy],
        "metrics": scores,
        "llm_usage": _episode_usage(clear=True),
    }

    return rec


def _run_episode(
    row: dict,
    compiler: WorldsCompiler | None,
    objects_by_map: dict,
    cfg: RunConfig,
    row_index: int | None = None,
    provisional_sink: Callable[[dict], None] | None = None,
) -> dict | None:
    """Fly one episode and return its row; ``None`` when it never got a fair run.

    An infrastructure failure (``is_infra_fault``) propagates, and so does a
    row that does not parse: neither is the method's doing, and the caller
    re-queues the episode. Any other exception is the method failing on this
    episode, and it lands as a scored failure (``_crashed_rec``) rather than
    leaving the denominator.
    """
    episode = parse_episode(row, row_index=row_index)
    flown: list[tuple[float, float]] = []
    t0 = time.monotonic()
    try:
        return _fly_episode(
            episode, compiler, objects_by_map, cfg,
            provisional_sink=provisional_sink, flown=flown,
        )
    except Exception as exc:  # classified, never swallowed
        if is_infra_fault(exc):
            raise
        log.exception(
            "episode %s raised %s; it lands as a scored failure",
            episode.episode_id, type(exc).__name__,
        )
        return _crashed_rec(
            cfg=cfg, episode=episode, exc=exc, flown=flown, wall_s=time.monotonic() - t0,
        )


def _crashed_rec(
    *,
    cfg: RunConfig,
    episode: CityNavEpisode,
    exc: BaseException,
    flown: list[tuple[float, float]],
    wall_s: float,
) -> dict:
    """The row of an episode the method raised on: a scored failure.

    SR and SPL are 0, and no commit is credited. ``flown`` is the replay's
    track when the replay ran before the raise; OSR reads it, and with
    nothing flown the drone stands at its start and OSR is 0, as for a
    pre-flight abort. The error and its traceback ride on the row, beside
    the wall and the tokens spent until the raise.
    """
    start = (float(episode.start_xy[0]), float(episode.start_xy[1]))
    track = [(float(p[0]), float(p[1])) for p in flown] or [start]
    final = track[-1]
    scores = score_goal_prediction_citynav_native(
        final_pos_xy=final,
        pred_xy=final,
        target_xy=episode.target_xy,
        pos_trajectory=track,
        pred_trajectory=[final],
        success_dist_m=cfg.success_radius_m,
    )
    zeroed = ["SR", "sr_pos_to_goal", "sr_pred_to_goal", "osr_pred_to_goal"]
    if not flown:
        zeroed += ["OSR", "osr_pos_to_goal"]
    for key in zeroed:
        scores[key] = 0
    scores["spl_pos"] = 0.0
    scores["referent_bucket"] = classify_referent(episode.description)
    scores["steps_taken"] = max(0, len(flown) - 1)
    scores["compile_s"] = round(wall_s, 2)
    scores["phase_s"] = dict.fromkeys(_STOP_PHASES, 0.0)
    scores["detected_nodes"] = 0
    scores["commit_step"] = None
    scores["commit_fired"] = False
    return {
        "episode_id": episode.episode_id,
        "map_name": episode.map_name,
        "description": episode.description,
        "start_xy": list(episode.start_xy),
        "target_xy": list(episode.target_xy),
        "pred_xy": list(final),
        "final_pos_xy": list(final),
        "visited_xy": [list(p) for p in track],
        "metrics": scores,
        "llm_usage": _episode_usage(clear=True),
        "error": f"{type(exc).__name__}: {exc}",
        "traceback": "".join(traceback.format_exception(exc)),
    }


def _fly_episode(
    episode: CityNavEpisode,
    compiler: WorldsCompiler | None,
    objects_by_map: dict,
    cfg: RunConfig,
    *,
    provisional_sink: Callable[[dict], None] | None,
    flown: list[tuple[float, float]],
) -> dict | None:
    """The episode's flight and its row. ``flown`` takes the replay's track
    as soon as the replay has flown it."""
    objs_for_map = objects_by_map.get(episode.map_name, [])
    if not objs_for_map:
        log.warning("  skip %s: no CityRefer objects", episode.episode_id)
        return None

    graph_stem = tile_stem(episode.map_name)
    log.info("tile_stem=%s map_name=%s", graph_stem, episode.map_name)
    try:
        assets = load_block_assets(episode.map_name, cfg.cell_size_m)
        # The bake ships every block's graph; a missing one fails loud
        # rather than rebuilding edges on a bench worker with no GPU.
        graph = load_graph(graph_stem)

        # Attach a mask cache so runtime upserts produce the same
        # contains/overlaps/adjacent/None edge semantics as the tile bake.
        # Seeded from the per-tile features.json so prebake masks use their
        # precise cell lists; detected nodes extend the stack row by row.
        #
        # Resume path: try a co-located ``_mask_cache.npz`` sidecar first;
        # skips the ~400ms rebuild when the prebake graph hasn't moved under
        # it. Hash mismatch just warns and falls back to the in-process
        # rebuild.
        loaded_cache = None
        if cfg.perception_resume_mask_cache:
            loaded_cache = load_mask_cache(
                graph_stem,
                graph,
                expected_grid_shape=tuple(assets.grid_shape),
            )
        if loaded_cache is None:
            attach_mask_cache(graph, assets.grid_shape, features=assets.base_features)
    except _BLOCK_ASSET_FAULTS as exc:
        raise BlockAssetError(f"{episode.map_name}: {exc}") from exc

    start_xy = episode.start_xy
    start_alt_m, ortho_ground_z_m = _sample_start_altitude(cfg, episode)
    if cfg.policy != "worlds":
        # The seam: a baseline takes the loaded episode from here and hands
        # back the same row the scoring epilogue below would. Its entry is
        # resolved by name (``POLICIES``): the baselines build on this
        # module, so it never imports them.
        return policy_entry(cfg.policy)(
            cfg=cfg,
            episode=episode,
            assets=assets,
            graph=graph,
            start_alt_m=start_alt_m,
            ground_z_m=ortho_ground_z_m,
        )
    state = EpisodeState(
        pose_xy=start_xy,
        altitude_m=start_alt_m,
        graph=graph,
    )
    # Runtime observations accumulate in the SAME graph as prebaked nodes;
    # ``provenance`` is the only tag separating them. The belief engine
    # mutates ``graph`` in place via worlds.sws.graph.upsert_*; downstream
    # consumers that filter by provenance get the right detected subset.
    state.record_visit()

    grid_h, grid_w = assets.grid_shape
    world_state = WorldState(
        grid_domain=GridDomain(
            height=grid_h, width=grid_w, cell_size_m=float(assets.cell_size_m)
        ),
        scene=assets.scene,
        object_graph=graph,
    )

    perception = make_perception(cfg)

    # Build the search loop. The SAM concept setter pushes the post-compile
    # concept union into the segmenter's concept provider;
    # ``sam_concept_freezer`` is invoked once after the pre-flight compile
    # finishes so the catalogue can't drift on subsequent in-flight compile
    # turns; see the freeze rationale on ``ReasonerUnionConceptProvider``.
    sam_concept_freezer = perception.concept_provider.freeze
    search_loop = SearchLoop(
        SearchLoopConfig.from_env(),
        world_state,
        tile_origin_xy=(assets.bounds.x_min, assets.bounds.y_min),
        tile_name=f"citynav::{assets.map_name}",
        base_features=assets.base_features,
        compiler=compiler,
        sam_concept_setter=perception.concept_provider.set_concepts,
        ortho_ground_z_m=ortho_ground_z_m,
    )
    search_loop.start(prebake_graph=graph, runtime_graph=graph)

    tile_frame = TileFrame(
        x_min=float(assets.bounds.x_min),
        y_min=float(assets.bounds.y_min),
        cell_size_m=float(assets.cell_size_m),
        grid_shape=tuple(assets.grid_shape),
    )
    # Resolve the per-episode SensorSpec. Its ``description`` is patched
    # into the Reasoner system prompts by ``build_compiler``; the
    # ortho observation itself is the nadir orthographic crop
    # and does not use the intrinsics.
    sensor = resolve_sensor(cfg.sensor) if cfg.sensor else None
    state.sensor_spec = sensor
    search_loop.state.sensor_spec = sensor
    t_start = time.monotonic()

    steps_taken = 0

    # The replay starts from the spawn pose: CityNav's six-action contract
    # (Lee et al. 2406.14240v3) is flown after the sweep, by
    # ``synthesize_compliant_trajectory``.
    _synth_start_pose_xyh = (
        float(state.pose_xy[0]),
        float(state.pose_xy[1]),
        float(state.heading_deg),
    )
    _synth_start_alt = float(state.altitude_m)

    def _drain_compile_result(turn_step: int, turn_result: CompileTurnResult | None):
        """Apply a completed compile to the run log."""
        if turn_result is None:
            return
        log.info(
            "%s",
            _summarize_turn(
                step=turn_step,
                result=turn_result.raw,
                state=state,
                target_xy=episode.target_xy,
            ),
        )

    # Pre-flight blocking compile: the drone never takes off into an
    # uncompiled state.
    log.info("Pre-flight: running blocking initial compile before takeoff")
    _t_pre_start = time.perf_counter()
    try:
        pre_result = search_loop.update_compile(
            step_idx=0,
            pose_xy=state.pose_xy,
            altitude_m=state.altitude_m,
            heading_deg=state.heading_deg,
            instruction=episode.description,
        )
    except CompileInfraError as exc:
        _workdir = os.environ.get("SEARCH_COMPILE_WORKDIR")
        _write_pre_flight_health(
            Path(_workdir) if _workdir else None,
            {
                "kind": "preflight_compile",
                "status": "infra_error",
                "cause": exc.cause_tag,
                "message": str(exc),
            },
        )
        log.error(
            "pre-flight compile FAILED on INFRASTRUCTURE "
            "(reason=%s); the reasoners were valid -- this is NOT a "
            "model/grounding miss. Aborting before takeoff. "
            "instruction=%r",
            exc.cause_tag,
            episode.description,
        )
        # The episode never got a fair run: ``is_infra_fault`` reads it
        # as infrastructure, and the attempt is re-queued, never scored.
        raise
    _drain_compile_result(0, pre_result)
    log.info(
        "Pre-flight: initial compile done in %.1fs",
        time.perf_counter() - _t_pre_start,
    )
    # Lock the SAM-video concept catalogue to whatever the pre-flight
    # compile produced. The SearchLoop has already pushed the
    # turn-0 union into the provider via ``sam_concept_setter``
    # inside ``update_compile``; freezing here makes any subsequent
    # in-flight compile turn (new operator intel) a no-op for the
    # video tracker. Frozen even when ``pre_result`` is None so a
    # crashed pre-flight can't be patched later by a stray turn.
    sam_concept_freezer()

    # Tour-has-at-least-one-stop gate. The synthesizer wrote
    # tour.json under ``compile/turn_NNNN/``; the executor reads
    # the same file below. If zero stops survived (every alive
    # reasoner produced no pose-resolvable observations, or
    # every reasoner was broken), abort before takeoff.
    feature_tour = FeatureTour.from_tour_json(os.environ.get("SEARCH_COMPILE_WORKDIR"))
    if not feature_tour.viewpoints:
        pre_raw = pre_result.raw if pre_result is not None else {}
        ensemble = pre_raw.get("ensemble") or {}
        n_valid = int(ensemble.get("n_valid") or 0)
        alive = list(ensemble.get("alive_rids") or [])
        broken = list(ensemble.get("broken_rids") or [])
        if not alive and not broken:
            reason = "no_plans"
        elif alive:
            # Reasoners survived the broken filter but the
            # synthesizer produced zero stops -- every observation
            # failed pose resolution or had no grounded leaf.
            reason = "no_pose_resolvable_observations"
        else:
            reason = "all_reasoners_broken"
        _workdir = os.environ.get("SEARCH_COMPILE_WORKDIR")
        _write_pre_flight_health(
            Path(_workdir) if _workdir else None,
            {
                "kind": "preflight_compile",
                "status": "no_tour",
                "cause": reason,
                "n_valid": n_valid,
                "alive_rids": alive,
                "broken_rids": broken,
            },
        )
        log.error(
            "pre-flight compile produced no tour stops "
            "(reason=%s, n_valid=%d, alive_rids=%s, broken_rids=%s); "
            "aborting before takeoff (instruction=%r)",
            reason,
            n_valid,
            alive,
            broken,
            episode.description,
        )
        # No committed target (all reasoners broken / no resolvable
        # tour) means the drone never takes off. Record a scored
        # FAILURE (SR_pred=SR_pos=0, NE=start->target) instead of
        # returning None, so every completed episode carries metrics
        # and downstream scoring never has to treat a legitimate
        # no-commit failure as missing/None.
        _pred_xy = (float(episode.start_xy[0]), float(episode.start_xy[1]))
        _pos_traj = [_pred_xy]
        _scores = score_goal_prediction_citynav_native(
            final_pos_xy=_pred_xy,
            pred_xy=_pred_xy,
            target_xy=episode.target_xy,
            pos_trajectory=_pos_traj,
            pred_trajectory=[_pred_xy],
            success_dist_m=cfg.success_radius_m,
        )
        # No target was committed and the drone never flew: the episode
        # fails on every success key, headline and family alike
        # (start-near-target would otherwise score a spurious hit), while
        # NE stays the honest start->target distance.
        for _key in (
            "SR", "OSR", "sr_pos_to_goal", "sr_pred_to_goal",
            "osr_pos_to_goal", "osr_pred_to_goal",
        ):
            _scores[_key] = 0
        _scores["spl_pos"] = 0.0
        _scores["referent_bucket"] = classify_referent(episode.description)
        _scores["steps_taken"] = 0
        _scores["compile_s"] = round(time.monotonic() - t_start, 2)
        _scores["phase_s"] = dict.fromkeys(_STOP_PHASES, 0.0)
        _scores["detected_nodes"] = 0
        _scores["commit_step"] = None
        _scores["commit_fired"] = False
        _scores["min_dist_to_target_m"] = round(
            _scores.get("ne_pos_to_goal", 0.0), 1
        )
        _scores["frames_within_R20"] = 0
        _scores["frames_within_R200"] = 0
        _scores["no_tour_reason"] = reason
        return {
            "episode_id": episode.episode_id,
            "map_name": episode.map_name,
            "description": episode.description,
            "start_xy": list(episode.start_xy),
            "target_xy": list(episode.target_xy),
            "pred_xy": list(_pred_xy),
            "final_pos_xy": list(_pred_xy),
            "visited_xy": [list(p) for p in _pos_traj],
            "metrics": _scores,
            "llm_usage": _episode_usage(clear=True),
        }

    # Never-None floor: stream a scored provisional prediction (the
    # compiler's best pre-flight binding) before takeoff. If the runner is
    # SIGKILLed mid-flight (Slurm cgroup OOM), this row is what
    # the row carries instead of nothing; the real commit
    # appends a superseding row at episode end. Best-effort; a failure
    # here must never abort the flight.
    if provisional_sink is not None:
        try:
            provisional_sink(
                _build_provisional_rec(
                    episode=episode,
                    cfg=cfg,
                    feature_tour=feature_tour,
                    start_xy=state.pose_xy,
                )
            )
        except OSError as exc:
            log.warning("provisional prediction write failed (non-fatal): %s", exc)

    # Compliant-parallel sweep: Phase A batched render+SAM, Phases B and C
    # each stop's Examiner and Reasoner rounds, Phase D the Judge producing
    # the commit. The sweep is COMPUTE only;
    # ``synthesize_compliant_trajectory`` then rebuilds
    # ``visited_xy``/``pred_xy`` from a deterministic discrete-action
    # replay of the tour + the commit leg (no perception, no LLM) so
    # benchmarks.citynav.scoring derives fully CityNav-compliant OSR/SPL/NE.
    phase_s, late_stop_results = _compliant_parallel_sweep(
        cfg=cfg,
        state=state,
        assets=assets,
        episode=episode,
        tile_frame=tile_frame,
        perception=perception,
        search_loop=search_loop,
        feature_tour=feature_tour,
    )
    steps_taken = synthesize_compliant_trajectory(
        cfg=cfg,
        state=state,
        episode=episode,
        feature_tour=feature_tour,
        start_pose_xyh=_synth_start_pose_xyh,
        start_alt=_synth_start_alt,
    )
    flown.extend(state.visited_xy)

    # When the sweep ended without a committed target (nothing the ladder
    # could ground), the Judge is asked once more with its extensions
    # spent, after the replay, so that commit leaves the scored pose
    # unchanged.
    if state.belief_snapshot is None or state.belief_snapshot.confirmed_target_xy is None:
        search_loop.spend_judge_extensions()
        decision = search_loop.judge_tour_end(
            operator_intel="",
            workdir=os.environ.get("SEARCH_COMPILE_WORKDIR"),
        )
        state.belief_snapshot = search_loop.snapshot()
        if decision is not None and state.belief_snapshot.confirmed_target_xy is not None:
            log.info(
                "post-loop forced choice: fid=%s centroid=%s pose_at_stop=%s",
                state.belief_snapshot.locked_detection_id,
                state.belief_snapshot.confirmed_target_xy,
                state.pose_xy,
            )

    compile_s = time.monotonic() - t_start

    rec = finish_episode(
        cfg=cfg,
        episode=episode,
        state=state,
        steps_taken=steps_taken,
        phase_s=phase_s,
        compile_s=compile_s,
    )
    # Stop results the round deadline discarded: the evidence the Judge
    # never read, counted so a deadline-bound run is visible on its rows.
    rec["metrics"]["late_stop_results"] = late_stop_results
    # What the transport cost without failing the episode: SAHI tiles the
    # segmenter could not answer (their objects are missing from the frame)
    # and Reasoner rounds the serve's weather ended without a ranking.
    rec["metrics"]["sam_tiles_failed"] = int(getattr(perception, "sahi_tiles_failed", 0))
    rec["metrics"]["stop_rounds_lost_to_transport"] = int(
        search_loop.state.stop_rounds_lost_to_transport
    )
    return rec






_STATUS_KEYS_FOR_SUMMARY = (
    "resolved",
    "substituted",
    "no_search",
    "no_match",
    "off_tile",
    "failed",
)


def _summarize_turn(
    *,
    step: int,
    result: dict,
    state: EpisodeState,
    target_xy: tuple[float, float],
) -> str:
    """One-line per-turn summary for ``flight/turns.log``."""
    receipt = result.get("receipt") or {}
    clauses = receipt.get("clauses") or []
    by_status: dict[str, int] = {}
    for c in clauses:
        s = str((c or {}).get("status") or "unknown")
        by_status[s] = by_status.get(s, 0) + 1
    status_field = "/".join(
        f"{k}={by_status.get(k, 0)}" for k in _STATUS_KEYS_FOR_SUMMARY
    )

    dist_to_target = math.hypot(
        float(state.pose_xy[0]) - float(target_xy[0]),
        float(state.pose_xy[1]) - float(target_xy[1]),
    )

    ensemble = result.get("ensemble") or {}
    alive_rids = list(ensemble.get("alive_rids") or [])
    broken_rids = list(ensemble.get("broken_rids") or [])
    launch_l = int(ensemble.get("launch_l") or 0)
    target_noun = receipt.get("target_noun") or "?"
    llm_summary = (
        f"target={target_noun!r} reasoners={len(alive_rids)}/{launch_l} "
        f"alive={alive_rids} broken={broken_rids}"
    )
    return (
        f"turn={step} dist_target={dist_to_target:.0f}m "
        f"{status_field} llm_decision={llm_summary}"
    )


# ---------------------------------------------------------------------------
# The compiler, the policy, and one episode's dispatch
# ---------------------------------------------------------------------------


def policy_entry(policy: str) -> Callable[..., dict]:
    """The callable that flies an episode under ``policy`` (a baseline), as
    :data:`benchmarks.citynav.run.config.POLICIES` names it: called with the
    loaded episode (``cfg``, ``episode``, ``assets``, ``graph``,
    ``start_alt_m``, ``ground_z_m``), it returns the episode's row."""
    entry = POLICIES[policy]
    if entry is None:
        raise ValueError(f"policy {policy!r} is this runner's own; it has no entry to resolve")
    module, _, name = entry.partition(":")
    return getattr(importlib.import_module(module), name)

def build_compiler(cfg: RunConfig) -> WorldsCompiler | None:
    """Construct the WorldsCompiler (sensor-patched system prompts).

    Extracted verbatim from the inline ctor so the persistent
    episode-server path builds an identical compiler. The active sensor
    description is patched into the Reasoner system prompts so
    ``sam_concepts`` stays constrained to surfaces the rig can observe.
    """
    if cfg.policy != "worlds":
        # A baseline fills the seam itself; there is no compiler to build.
        return None
    _sensor = resolve_sensor(cfg.sensor) if cfg.sensor else None
    _sensor_description = _sensor.description if _sensor is not None else ""
    # A shell/.env LLM_MODEL is the wire id sent to the endpoint and wins over
    # the yaml served-model-name, matching the setdefault (env-wins) contract
    # every other knob uses (see _export_yaml_env) and the .env.example docs.
    # The yaml llm_model is the fallback served-model-name for a keyless
    # self-hosted serve when LLM_MODEL is unset.
    model = os.environ.get("LLM_MODEL") or cfg.llm_model
    if model:
        return WorldsCompiler(
            model=model, sensor_description=_sensor_description
        )
    return WorldsCompiler(sensor_description=_sensor_description)


def dispatch_one(
    *,
    row: dict,
    orig_idx: int,
    idx: int,
    total: int,
    compiler: WorldsCompiler | None,
    objects_by_map: dict,
    cfg: RunConfig,
    provisional_sink: Callable[[dict], None],
) -> tuple[dict | None, str | None]:
    """Run one episode and return its row.

    ``_run_episode`` lands the method's own failures as scored rows, so an
    exception reaching here never got a fair run: an infrastructure fault
    or a row that does not parse. It is logged with its traceback, the
    CUDA/CuPy-OOM or infra token is emitted when it applies, and no row is
    returned. Returns ``(rec, None)``, or ``(None, infra)`` naming why the
    attempt never got a fair run: ``cuda_oom``, the exception's class, or
    ``no_record`` when the episode returned none (a block with no answer
    key). The runner records it as ``infra`` and re-queues the episode.
    ``provisional_sink`` takes the pre-flight floor row
    (:func:`_build_provisional_rec`) before takeoff.
    """
    try:
        rec = _run_episode(
            row,
            compiler,
            objects_by_map,
            cfg,
            row_index=orig_idx,
            provisional_sink=provisional_sink,
        )
    except Exception as e:
        log.error("  fail row %d: %s", idx, e)
        traceback.print_exc(limit=30)
        try:
            _eid = parse_episode(row, row_index=orig_idx).episode_id
        except Exception:
            _eid = f"row{orig_idx}"
        if is_cuda_oom(e):
            # Deterministic, greppable token for the bench accounting
            # layer: this episode died on a CUDA/CuPy contention OOM before
            # committing a prediction, so it is an infra abort to re-queue
            # and exclude from SR, not a genuine zero.
            log.error("CITYNAV_EPISODE_OOM_ABORT episode_id=%s", _eid)
            return None, "cuda_oom"
        if is_transient_infra(e):
            # Transient shared-server / network fault: the reasoner or the
            # segmenter unreachable, a 5xx, a reset, a timeout under
            # contention. The algorithm never got a fair run.
            log.error(
                "CITYNAV_EPISODE_INFRA_ABORT episode_id=%s type=%s",
                _eid,
                type(e).__qualname__,
            )
        return None, type(e).__qualname__
    if rec is None:
        return None, "no_record"
    m = rec["metrics"]
    log.info(
        "[%d/%d] %s NE=%.1f SR=%d steps=%d det=%d (%.1fs)",
        idx + 1,
        total,
        rec["episode_id"],
        m["NE"],
        m["SR"],
        m["steps_taken"],
        m["detected_nodes"],
        m["compile_s"],
    )
    return rec, None
