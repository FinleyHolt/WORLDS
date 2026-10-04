"""One mission of the paper's method, held open for a vehicle to fly.

The bench's ``_run_episode`` teleports the drone to every stop, renders all
the frames, and replays a legal trajectory afterwards. A flight cannot: the
vehicle is somewhere, it flies to the next stop, and the harness observes
where it actually is. :class:`FlightHarness` therefore holds one mission
open and answers three questions from the executor that owns the vehicle:

* :meth:`start`: compile the operator's instruction over the world state at
  the launch pose and return the tour to fly.
* :meth:`at_stop`: the vehicle is at a stop, here is its pose and, on a
  camera, its frame. Segment, project, fold into the graph, run the
  Examiner and the per-stop Reasoner round, and say what comes next: the
  next stop, more stops the Judge asked for, or the commit.
* :meth:`tasking`: the operator revised the instruction, from this pose.
  Recompile over the same world state and return the new tour.

Every call reuses the engine the bench runs (:mod:`worlds.search`) and the
same phase order as the bench's sweep, one stop at a time, so a flight and
a bench episode differ in the vehicle and in nothing the method does. The
differences that are deliberate: the Examiner reads the marked frame of the
stop it verifies (the sweep's batch order leaves it text-only past two
stops), the segmenter's concept union grows with each compile instead of
freezing after the first, and a revised instruction replaces the tour from
the vehicle's pose instead of being flown pre-takeoff.

Rows land through :mod:`benchmarks.citynav.run_benchmark.record` and one
``run_manifest.json`` per out root, so ``run_report`` reads a flight as it
reads a bench run.
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks.citynav import episodes as _episodes
from benchmarks.citynav.run_benchmark import record
from benchmarks.citynav.run_manifest import build_manifest
from worlds.bench.adapter import load_split, parse_episode
from worlds.bench.episode import EpisodeState
from worlds.bench.eval import classify_referent, score_goal_prediction_citynav_native
from worlds.bench.feature_tour import FeatureTour
from worlds.bench.paths import CITYNAV_NATIVE_RGBD_DIR, followups_path, split_path, tile_stem
from worlds.bench.run_citynav import (
    _apply_judge_extension,
    _build_compiler,
    _load_block_assets,
    _load_config,
    _load_episode_graph,
    _make_perception,
    _stop_observations_from_tour,
)
from worlds.llm.endpoint_spec import discover_and_install
from worlds.llm.http import episode_usage
from worlds.perception.concepts import ReasonerUnionConceptProvider
from worlds.perception.frame_observation import live_observation
from worlds.perception.geolocate import TileFrame
from worlds.perception.observation import crop_observation
from worlds.perception.ortho.detection_stamping import project_and_stamp_ortho_detections
from worlds.perception.ortho.ground_level import GROUND_LEVEL
from worlds.perception.sam.detect_client import SamServerOutage
from worlds.perception.sensor_spec import resolve_sensor
from worlds.search import SearchLoop, SearchLoopConfig
from worlds.search.commit_decision import commit_decision_path, write_commit_decision
from worlds.search.reasoning.errors import CompileInfraError
from worlds.sws import GridDomain, WorldState
from worlds.sws.graph import attach_mask_cache
from worlds.sws.graph.mask_cache import load_mask_cache

log = logging.getLogger(__name__)

#: The transcript the console renders and ``conversation.jsonl`` holds.
CONVERSATION_JSONL = "conversation.jsonl"
#: How often the segmenter is asked again when its server is out, and how
#: long between asks; a vehicle holds its pose meanwhile.
SAM_RETRIES = 3
SAM_RETRY_S = 5.0
_PHASES = ("render", "segment", "project", "fold", "examine")


@dataclass(frozen=True)
class Stop:
    """One stop to fly: where, how high, which way to face, and why."""

    stop_id: str
    xy: tuple[float, float]
    z: float
    heading_deg: float
    intent: str = ""

    def as_json(self) -> dict[str, Any]:
        return {
            "stop_id": self.stop_id,
            "xy": [self.xy[0], self.xy[1]],
            "z": self.z,
            "heading_deg": self.heading_deg,
            "intent": self.intent,
        }


@dataclass(frozen=True)
class Tour:
    """The stops still to fly, from the vehicle's next one."""

    turn: int
    stops: list[Stop]

    def as_json(self) -> dict[str, Any]:
        return {"turn": self.turn, "stops": [s.as_json() for s in self.stops]}


@dataclass(frozen=True)
class Decision:
    """What the harness says after a stop: ``next`` (fly on), ``tour`` (the
    Judge appended stops), ``commit`` (fly to ``xy`` and hold), or ``ended``
    (no commit was possible; ``row`` landed)."""

    kind: str
    tour: Tour | None = None
    fid: str | None = None
    name: str | None = None
    xy: tuple[float, float] | None = None
    commit_path: str | None = None
    row: dict | None = None

    def as_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {"event": self.kind}
        if self.tour is not None:
            out.update(self.tour.as_json())
        if self.kind == "commit":
            out.update(
                {"fid": self.fid, "name": self.name, "xy": list(self.xy or ()),
                 "commit_path": self.commit_path}
            )
        if self.row is not None:
            out["row"] = self.row
        return out


@dataclass
class _Mission:
    mission_id: str
    map_name: str
    instruction: str
    workdir: Path
    target_xy: tuple[float, float] | None
    assets: Any
    graph: Any
    state: EpisodeState
    perception: Any
    search_loop: SearchLoop
    tile_frame: TileFrame
    sensor: Any
    ground_z: float
    #: The height the tour is flown at, from the config: a stop that names no
    #: height of its own flies here, wherever the vehicle happens to be.
    cruise_z: float = 0.0
    feature_tour: FeatureTour = field(default_factory=FeatureTour.empty)
    frame_counter: int = 0
    turns: int = 0
    phase_s: dict[str, float] = field(default_factory=lambda: {k: 0.0 for k in _PHASES})
    t_start: float = field(default_factory=time.monotonic)
    log_handler: logging.Handler | None = None
    commit: tuple[str, str, tuple[float, float], str] | None = None


def bearing_deg(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Heading from ``a`` to ``b``: 0 north, clockwise positive."""
    return math.degrees(math.atan2(b[0] - a[0], b[1] - a[1])) % 360.0


class FlightHarness:
    """The engine, warm, flying one mission at a time.

    Construction pays the cold start once (config, endpoint discovery, the
    compiler, the manifest); every mission after reuses it, which is what
    lets a sortie fly the paper's missions back to back.
    """

    def __init__(self, config_path: str | Path, out_root: str | Path, *, split: str = "stanford_paper") -> None:
        self.config_path = Path(config_path)
        self.out_root = Path(out_root)
        self.out_root.mkdir(parents=True, exist_ok=True)
        self.cfg = _load_config(str(self.config_path))
        self.spec = discover_and_install()
        self.compiler = _build_compiler(self.cfg)
        self.split = split
        self.catalog = load_catalog(split)
        sensor = resolve_sensor(self.cfg.sensor) if self.cfg.sensor else None
        build_manifest(
            out_root=self.out_root, config_path=self.config_path, split=split,
            sample_seed=0, sample_offset=0, limit=0, workers=1,
            episode_ids=[m["episode_id"] for m in self.catalog],
            sensor_description=sensor.description if sensor else "", cfg=self.cfg,
            log=log.info,
        )
        self.mission: _Mission | None = None
        #: Told every transcript row as it is said; the stdio server streams it.
        self.on_transcript: Callable[[dict], None] | None = None

    # -- the mission ---------------------------------------------------------

    def _open_mission(
        self,
        *,
        instruction: str,
        map_name: str,
        start_xy: tuple[float, float],
        altitude_m: float | None = None,
        heading_deg: float = 0.0,
        episode_id: str | None = None,
        target_xy: tuple[float, float] | None = None,
    ) -> None:
        """Open a mission at the launch pose, up to but not including the
        compile. :meth:`start` compiles; :meth:`resume` restores one."""
        if self.mission is not None:
            raise RuntimeError(f"mission {self.mission.mission_id} is open; end it first")
        cfg = self.cfg
        mission_id = episode_id or f"{map_name}::adhoc"
        workdir = record.mint_workdir(self.out_root, mission_id)
        (workdir / "flight").mkdir(parents=True, exist_ok=True)
        os.environ["SEARCH_COMPILE_WORKDIR"] = str(workdir)
        self.compiler.workdir = workdir
        handler = logging.FileHandler(workdir / "run.log")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-5s %(name)s: %(message)s"))
        logging.getLogger().addHandler(handler)

        assets = _load_block_assets(map_name, [], cfg.cell_size_m)
        graph = _load_episode_graph(tile_stem(map_name), cfg, assets, map_name)
        loaded = None
        if cfg.perception_resume_mask_cache:
            loaded = load_mask_cache(tile_stem(map_name), graph, expected_grid_shape=tuple(assets.grid_shape))
        if loaded is None:
            attach_mask_cache(graph, assets.grid_shape, features=assets.base_features)

        ground = float(GROUND_LEVEL[map_name])
        # The tour is compiled and flown at the config's cruise; the vehicle's
        # own height at start only says where it is now.
        cruise_z = min(max(float(cfg.altitude_m), ground + 1.0), float(cfg.altitude_cap_m))
        alt = cruise_z if altitude_m is None else min(max(float(altitude_m), ground + 1.0), float(cfg.altitude_cap_m))
        state = EpisodeState(pose_xy=(float(start_xy[0]), float(start_xy[1])), altitude_m=cruise_z, graph=graph)
        state.heading_deg = float(heading_deg)
        state.record_visit()

        grid_h, grid_w = assets.grid_shape
        world_state = WorldState(
            grid_domain=GridDomain(height=grid_h, width=grid_w, cell_size_m=float(assets.cell_size_m)),
            scene=assets.scene, object_graph=graph,
        )
        perception = _make_perception(cfg, [])
        setter = None
        cp = getattr(perception, "concept_provider", None)
        if isinstance(cp, ReasonerUnionConceptProvider):
            # The union GROWS across compiles: a revision that names a new
            # object, or a find-my-car that needs "car", widens what the
            # segmenter looks for. The bench freezes after turn 0 instead.
            def setter(concepts, _cp=cp):
                _cp.set_concepts([*_cp.concepts_for(), *concepts])

        search_loop = SearchLoop(
            SearchLoopConfig.from_env(), world_state,
            tile_origin_xy=(assets.bounds.x_min, assets.bounds.y_min),
            tile_name=f"citynav::{assets.map_name}",
            base_features=assets.base_features,
            compiler=self.compiler,
            sam_concept_setter=setter,
            satellite_view=assets.satellite_view,
            observation_backend=cfg.observation_backend,
            ortho_ground_z_m=ground,
        )
        search_loop.start(prebake_graph=graph, runtime_graph=graph)
        state._engine_ref = search_loop
        tile_frame = TileFrame(
            x_min=float(assets.bounds.x_min), y_min=float(assets.bounds.y_min),
            cell_size_m=float(assets.cell_size_m), grid_shape=tuple(assets.grid_shape),
        )
        sensor = resolve_sensor(cfg.sensor) if cfg.sensor else None
        state.sensor_spec = sensor
        search_loop.state.sensor_spec = sensor

        self.mission = _Mission(
            mission_id=mission_id, map_name=map_name, instruction=instruction, workdir=workdir,
            target_xy=(float(target_xy[0]), float(target_xy[1])) if target_xy else None,
            assets=assets, graph=graph, state=state, perception=perception,
            search_loop=search_loop, tile_frame=tile_frame, sensor=sensor, ground_z=ground,
            cruise_z=cruise_z, log_handler=handler,
        )
        log.info("mission %s: %r from %s (vehicle z=%.1f, cruise z=%.1f)", mission_id, instruction,
                 state.pose_xy, alt, cruise_z)
        self._say("instruction", instruction)

    def start(self, **kw) -> Tour:
        """Open a mission at the launch pose and compile the instruction.

        Returns the tour to fly; an empty one means no Reasoner grounded a
        stop, and :meth:`end` lands the row.
        """
        self._open_mission(**kw)
        self._compile(kw["instruction"], first=True)
        return self.remaining()

    def resume(self, src_workdir: str | Path, *, turn: int | None = None, **kw) -> Tour:
        """Open a mission and restore a prior compile instead of paying for one.

        The compile is the slow half of a mission and the field has the least
        time and the worst link to spend on it. A preflight compiled anywhere
        writes ``compile/turn_<NNNN>/`` under its workdir; this opens a fresh
        mission over the same world and restores that turn's concept union and
        tour, so the flight starts at the first stop.

        The restored tour is read from ``src_workdir``; everything this
        mission writes still lands in its own workdir, so a resumed flight is
        its own row and never overwrites the preflight it came from.
        """
        src = Path(src_workdir)
        self._open_mission(**kw)
        m = self._open()
        summary = m.search_loop.restore_from_workdir(
            src, instruction=kw["instruction"], turn=turn)
        # ponytail: the tour is the latest non-empty turn on disk, which is
        # the turn restore_from_workdir defaults to. A turn= that disagrees
        # with it would need from_tour_json to take one.
        m.feature_tour = FeatureTour.from_tour_json(src)
        self._say("resume", f"turn {summary['turn']} from {src.name}: "
                            f"{len(summary['sam_concepts'])} concept(s), "
                            f"{len(m.feature_tour.viewpoints)} stop(s)")
        return self.remaining()

    def remaining(self) -> Tour:
        """The stops from the vehicle's next one to the end of the tour."""
        m = self._open()
        vps = m.feature_tour.viewpoints
        prev = m.state.pose_xy
        stops: list[Stop] = []
        for vp in vps[m.feature_tour.cursor:]:
            z = float(vp.altitude_m) if vp.altitude_m is not None else float(m.cruise_z)
            z = min(max(z, m.ground_z + 1.0), float(self.cfg.altitude_cap_m))
            heading = float(vp.heading_deg) if vp.heading_deg is not None else bearing_deg(prev, vp.xy)
            stops.append(Stop(stop_id=str(vp.fid), xy=(float(vp.xy[0]), float(vp.xy[1])), z=z, heading_deg=heading))
            prev = vp.xy
        return Tour(turn=max(0, int(m.search_loop.state.compile_seq) - 1), stops=stops)

    def tasking(self, text: str, pose: dict[str, float] | None = None) -> Tour | None:
        """The operator's revision, from wherever the vehicle is.

        ``None`` when the text is the instruction already flying: nothing
        recompiles and the tour stands.
        """
        m = self._open()
        text = (text or "").strip()
        if not text or not m.search_loop.should_compile(text):
            return None
        if pose:
            self._set_pose(pose)
        self._say("tasking", text)
        self._compile(text, first=False)
        return self.remaining()

    def at_stop(self, stop_id: str, pose: dict[str, float], frame_rgb: np.ndarray | None = None,
                frame_corners_xy: list | None = None) -> Decision:
        """The vehicle is at a stop: perceive there, then say what comes next.

        ``frame_corners_xy`` is the frame's ground footprint when the caller
        posed it (the station's calibrated chain); without it the frame is
        sized from the sensor at the pose."""
        m = self._open()
        sl = m.search_loop
        vp = m.feature_tour.current()
        if vp is None:
            raise RuntimeError("no stop to observe: the tour is exhausted")
        if str(vp.fid) != str(stop_id):
            log.warning("at_stop: vehicle reports %s, the tour's next stop is %s", stop_id, vp.fid)
        cursor = m.feature_tour.cursor
        self._set_pose(pose)
        k = m.frame_counter
        m.state.step_idx = k
        m.state.record_visit()

        t = time.perf_counter()
        obs = self._observe(frame_rgb, frame_corners_xy)
        t = self._spend("render", t)
        detections = self._detect(obs)
        t = self._spend("segment", t)
        tracked = project_and_stamp_ortho_detections(
            detections, view_corners_xy=obs.ortho_view_corners_xy, rgb=obs.rgb, tile=m.tile_frame,
        )
        t = self._spend("project", t)
        sl.update_perception(
            step_idx=k, pose_xy=m.state.pose_xy, altitude_m=m.state.altitude_m,
            heading_deg=m.state.heading_deg, instruction=m.instruction,
            detections=detections, projected_masks=tracked,
            bounds_xy_min=(float(m.assets.bounds.x_min), float(m.assets.bounds.y_min)),
            cell_size_m=float(m.assets.cell_size_m), grid_shape=tuple(m.assets.grid_shape),
            sensor_frames_rgb=[np.asarray(obs.rgb)],
            view_corners_by_wedge=[obs.ortho_view_corners_xy],
        )
        m.state.belief_snapshot = sl.snapshot()
        t = self._spend("fold", t)

        # The stop's questions come from the tour being flown; a stop the
        # Judge appended carries none, as in the bench.
        stop_obs = _stop_observations_from_tour(cursor=cursor)
        prep = sl.advance_at_stop_prep(
            stop_id=str(vp.fid), pose_xy=m.state.pose_xy, alt_m=m.state.altitude_m,
            heading_deg=m.state.heading_deg, observations=stop_obs, step_idx=k,
            operator_intel=m.instruction, frame_idx=k,
        )
        with sl._lock:
            alive = sorted(sl.state.reasoner_alive_rids or set())
        replies: dict[int, Any] = {}
        packets: dict[int, str] = {}
        for rid in alive:
            reply, packet = sl.advance_at_stop_reasoner_for_rid(rid=rid, prep_record=prep)
            if packet is not None:
                packets[rid] = packet
            if reply is not None:
                replies[rid] = reply
        sl.advance_at_stop_finalize(
            prep_record=prep, alive_h=alive, replies_by_rid=replies,
            packets_by_rid=packets, workdir=str(m.workdir),
        )
        self._spend("examine", t)
        self._say_stop(vp.fid, detections, prep.observations_with_verdicts)

        m.frame_counter += 1
        m.feature_tour.cursor = cursor + 1
        if m.feature_tour.cursor < len(m.feature_tour.viewpoints):
            return Decision("next", tour=self.remaining())
        return self._judge()

    def end(self, reason: str = "commit", pose: dict[str, float] | None = None) -> dict:
        """Close the mission and land its row.

        ``pose`` is where the vehicle ended (the commit point, once it got
        there): it is the row's ``final_pos_xy`` and no visit, since a visit
        is an observation at a stop and the aircraft at the end of one
        mission is on another's leg under the interleaved runner. A mission
        the operator ends with no commit runs the Judge's forced schema
        first, as the bench does after its sweep. The decision on disk then
        says how the mission ended and how many stops it observed.
        """
        m = self._open()
        sl = m.search_loop
        if pose:
            self._set_pose(pose)
        snap = sl.snapshot()
        if snap.confirmed_target_xy is None and reason != "abort":
            with sl._lock:
                sl.state.judge_extension_count = max(
                    sl.state.judge_extension_count, int(sl._cfg.judge_max_extensions)
                )
            try:
                sl.judge_tour_end(operator_intel="", workdir=str(m.workdir))
            except Exception:  # noqa: BLE001 -- the row still lands, with no commit
                log.exception("forced judge_tour_end raised")
            snap = sl.snapshot()
            if snap.confirmed_target_xy is not None and m.commit is None:
                self._note_commit(snap)
        sl.shutdown()
        self._stamp_mission_end(m, reason)
        rec = self._row(snap, reason)
        landed = record.write_attempt(rec, workdir=m.workdir, out_root=self.out_root, status=_episodes.STATUS_OK)
        self._say("ended", f"{reason}: commit={landed.get('commit_fid')} via {landed.get('commit_path')}")
        if m.log_handler is not None:
            logging.getLogger().removeHandler(m.log_handler)
            m.log_handler.close()
        self.mission = None
        return landed

    # -- internals ---------------------------------------------------------

    def _open(self) -> _Mission:
        if self.mission is None:
            raise RuntimeError("no mission is open")
        return self.mission

    def _set_pose(self, pose: dict[str, float]) -> None:
        m = self._open()
        m.state.pose_xy = (float(pose["x"]), float(pose["y"]))
        if pose.get("z") is not None:
            m.state.altitude_m = min(max(float(pose["z"]), m.ground_z + 1.0), float(self.cfg.altitude_cap_m))
        if pose.get("heading_deg") is not None:
            m.state.heading_deg = float(pose["heading_deg"]) % 360.0

    def _compile(self, text: str, *, first: bool) -> None:
        m = self._open()
        sl = m.search_loop
        seq = 0 if first else int(sl.state.compile_seq)
        sl.begin_turn(t_s=time.time())
        t0 = time.perf_counter()
        try:
            if first:
                sl.update_compile(
                    step_idx=0, pose_xy=m.state.pose_xy, altitude_m=m.state.altitude_m,
                    heading_deg=m.state.heading_deg, instruction=text,
                )
            else:
                sl.update_compile_delta(
                    step_idx=seq, pose_xy=m.state.pose_xy, altitude_m=m.state.altitude_m,
                    heading_deg=m.state.heading_deg, instruction=text, synthesize=True,
                )
        except CompileInfraError as exc:
            self._say("compile", f"turn {seq} failed on infrastructure: {exc}")
            raise
        m.state.belief_snapshot = sl.snapshot()
        wall = time.perf_counter() - t0
        tour_path = m.workdir / "compile" / f"turn_{seq:04d}" / "tour.json"
        n_stops = 0
        if tour_path.is_file():
            n_stops = len(json.loads(tour_path.read_text()).get("stops") or [])
        if n_stops == 0:
            # ``from_tour_json`` would fall back to an older turn; a first
            # turn with no stops is an empty tour, a later one keeps the
            # tour being flown.
            if first:
                m.feature_tour = FeatureTour.empty()
            self._say("compile", f"turn {seq}: no stops resolved in {wall:.0f} s; the tour stands")
            return
        m.feature_tour = FeatureTour.from_tour_json(m.workdir)
        m.feature_tour.cursor = 0
        m.instruction = text
        m.turns += 1
        stops = ", ".join(str(vp.fid) for vp in m.feature_tour.viewpoints)
        self._say("compile", f"turn {seq}: {n_stops} stops in {wall:.0f} s: {stops}")

    def _observe(self, frame_rgb: np.ndarray | None, frame_corners_xy: list | None = None):
        m = self._open()
        cfg = self.cfg
        if frame_rgb is None:
            obs = crop_observation(
                m.assets.raster, m.state.pose_xy, cfg.fov_m,
                altitude_m=m.state.altitude_m,
                yaw_deg=0.0 if cfg.render_yaw == "north_up" else float(m.state.heading_deg),
                rgbd_dir=CITYNAV_NATIVE_RGBD_DIR, map_name=m.map_name,
                rgb_upscale_px=cfg.rgb_upscale_px,
            )
        else:
            if m.sensor is None:
                raise RuntimeError("a camera frame needs cfg.sensor to size its footprint")
            obs = live_observation(
                frame_rgb, pose_xy=m.state.pose_xy, altitude_m=m.state.altitude_m,
                yaw_deg=float(m.state.heading_deg), sensor=m.sensor,
                ground_z_m=m.ground_z, tile=m.tile_frame,
                north_up=(cfg.render_yaw == "north_up"),
                corners_xy=frame_corners_xy,
                upscale_px=cfg.rgb_upscale_px,
            )
        obs.tile = m.tile_frame
        return obs

    def _detect(self, obs) -> list:
        m = self._open()
        if m.perception is None:
            return []
        for attempt in range(1, SAM_RETRIES + 1):
            try:
                return m.perception.detect(obs, m.state.pose_xy, instruction_hint=m.instruction)
            except SamServerOutage as exc:
                if attempt == SAM_RETRIES:
                    raise
                log.warning("segmenter out (%s); holding %.0f s before asking again", exc, SAM_RETRY_S)
                time.sleep(SAM_RETRY_S)
        return []

    def _judge(self, depth: int = 0) -> Decision:
        m = self._open()
        sl = m.search_loop
        decision = sl.judge_tour_end(operator_intel=m.instruction, workdir=str(m.workdir))
        m.state.belief_snapshot = sl.snapshot()
        if decision is None:
            self._say("judge", "no reasoner grounds a target; ending without a commit")
            return Decision("ended", row=self.end("no_commit"))
        if decision.get("terminal") == "request_second_pass":
            asked = decision.get("viewpoints_to_revisit") or []
            pre = len(m.feature_tour.viewpoints)
            b = m.assets.bounds
            _apply_judge_extension(
                search_loop=sl, feature_tour=m.feature_tour, viewpoints=asked,
                bounds_tuple=(float(b.x_min), float(b.y_min), float(b.x_max), float(b.y_max)),
                cell_size_m=float(m.assets.cell_size_m),
            )
            added = len(m.feature_tour.viewpoints) - pre
            if added > 0:
                self._say("judge", f"second pass: {added} more stops ({decision.get('reason', '')})")
                return Decision("tour", tour=self.remaining())
            # Nothing the Judge named resolves on the graph; ask again, which
            # counts down to the forced schema. Bounded by the extension cap.
            if depth < int(sl._cfg.judge_max_extensions) + 1:
                return self._judge(depth + 1)
        snap = sl.snapshot()
        if snap.locked_detection_id is None or snap.confirmed_target_xy is None:
            self._say("judge", "no commit reached; ending")
            return Decision("ended", row=self.end("no_commit"))
        fid, name, xy, commit_path = self._note_commit(snap)
        return Decision("commit", fid=fid, name=name, xy=xy, commit_path=commit_path)

    def _note_commit(self, snap) -> tuple[str, str, tuple[float, float], str]:
        m = self._open()
        fid = str(snap.locked_detection_id)
        xy = (float(snap.confirmed_target_xy[0]), float(snap.confirmed_target_xy[1]))
        _fid, commit_path = record.read_commit(m.workdir)
        node = m.graph.nodes.get(fid)
        name = (getattr(node, "name", None) or getattr(node, "class_name", None) or fid) if node else fid
        m.commit = (fid, str(name), xy, commit_path)
        self._say("commit", f"{fid} ({name}) at ({xy[0]:.1f}, {xy[1]:.1f}) via {commit_path}")
        return m.commit

    def _stamp_mission_end(self, m: _Mission, reason: str) -> None:
        path = commit_decision_path(m.workdir)
        try:
            payload = json.loads(path.read_text())
        except OSError:
            return  # no commit reached disk: there is no decision to stamp
        payload["decision"].update(ended_by=reason, flights_flown=m.frame_counter)
        write_commit_decision(path, payload)

    def _row(self, snap, reason: str) -> dict:
        m = self._open()
        cfg = self.cfg
        final_pos_xy = (float(m.state.pose_xy[0]), float(m.state.pose_xy[1]))
        pred_xy = (
            (float(snap.confirmed_target_xy[0]), float(snap.confirmed_target_xy[1]))
            if snap.confirmed_target_xy is not None else final_pos_xy
        )
        visited = [(float(p[0]), float(p[1])) for p in m.state.visited_xy]
        scores: dict[str, Any] = {}
        if m.target_xy is not None:
            scores = score_goal_prediction_citynav_native(
                final_pos_xy=final_pos_xy, pred_xy=pred_xy, target_xy=m.target_xy,
                pos_trajectory=visited, pred_trajectory=[pred_xy],
                success_dist_m=cfg.success_radius_m,
            )
        scores["referent_bucket"] = classify_referent(m.instruction)
        scores["steps_taken"] = len(visited)
        scores["compile_s"] = round(time.monotonic() - m.t_start, 2)
        scores["phase_s"] = {k: round(v, 3) for k, v in m.phase_s.items()}
        scores["detected_nodes"] = sum(1 for n in m.graph.nodes.values() if n.provenance == "detected")
        scores["commit_step"] = snap.lock_step
        scores["commit_fired"] = bool(snap.lock_step is not None)
        scores["terminate_step"] = snap.terminate_step
        scores["turns"] = m.turns
        scores["ended_by"] = reason
        rec: dict[str, Any] = {
            "episode_id": m.mission_id,
            "map_name": m.map_name,
            "description": m.instruction,
            "start_xy": list(visited[0]) if visited else list(final_pos_xy),
            "pred_xy": list(pred_xy),
            "final_pos_xy": list(final_pos_xy),
            "visited_xy": [list(p) for p in visited],
            "compliant_parallel": False,
            "flight": True,
            "metrics": scores,
            "llm_usage": episode_usage(clear=True),
        }
        if m.target_xy is not None:
            rec["target_xy"] = list(m.target_xy)
        return rec

    def _spend(self, phase: str, t0: float) -> float:
        now = time.perf_counter()
        self._open().phase_s[phase] += now - t0
        return now

    def _say(self, kind: str, text: str) -> None:
        m = self._open()
        row = {"kind": kind, "stage": "flight", "turn_idx": m.frame_counter, "said": text, "t": time.time()}
        with (m.workdir / CONVERSATION_JSONL).open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        log.info("[%s] %s", kind, text)
        if self.on_transcript is not None:
            self.on_transcript(row)

    def _say_stop(self, fid: str, detections: list, observations: list[dict]) -> None:
        labels: dict[str, int] = {}
        for d in detections:
            label = str(getattr(d, "label", None) or getattr(d, "class_name", None) or "?")
            labels[label] = labels.get(label, 0) + 1
        seen = ", ".join(f"{k} x{v}" for k, v in sorted(labels.items(), key=lambda kv: -kv[1])[:8]) or "nothing"
        lines = [f"stop {fid}: segmented {seen}"]
        for o in observations:
            # ``advance_at_stop_prep`` pairs each observation with its verdict.
            v = o.get("verdict") if isinstance(o.get("verdict"), dict) else o
            if not isinstance(v, dict) or "predicates_passed" not in v:
                continue
            lines.append(
                f"examiner {v.get('candidate_fid') or v.get('target_fid')} "
                f"({int(v.get('n_crops') or 0)} crops, {float(v.get('confidence') or 0):.2f}): "
                f"PASS {v.get('predicates_passed')} FAIL {v.get('predicates_failed')} "
                f"UNKNOWN {v.get('predicates_unknown')}"
            )
        self._say("stop", "\n".join(lines))


def load_catalog(split: str) -> list[dict[str, Any]]:
    """The mission set a station lists: one entry per row, with its follow-ups."""
    rows = load_split(split_path(split))
    fp = followups_path(split)
    followups: dict[str, Any] = json.loads(fp.read_text()) if fp.is_file() else {}
    out: list[dict[str, Any]] = []
    for i, row in enumerate(rows):
        ep = parse_episode(row, row_index=i)
        fu = followups.get(ep.episode_id)
        out.append(
            {
                "episode_id": ep.episode_id,
                "instruction": ep.description,
                "followups": [fu] if isinstance(fu, str) else list(fu or []),
                "map": ep.map_name,
                "start_xy": list(ep.start_xy),
                "target_xy": list(ep.target_xy),
                "target_name": row.get("target_name"),
                "flight": row.get("flight"),
                "capability": row.get("capability"),
            }
        )
    return out
