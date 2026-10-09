"""One mission of the paper's method, held open for a vehicle to fly.

Unlike the bench, which teleports to every stop and replays afterwards, the
vehicle flies to each stop and the harness observes where it actually is.
:class:`FlightHarness` holds one mission open and answers the executor that
owns the vehicle:

* :meth:`start`: compile the operator's instruction over the world state at
  the launch pose and return the tour to fly.
* :meth:`at_stop`: the vehicle is at a stop, here is its pose and, on a
  camera, its frame. Segment, project, fold into the graph, run the
  Examiner and the per-stop Reasoner round, and say what comes next: the
  next stop, more stops the Judge asked for, or the commit.
* :meth:`tasking`: the operator revised the instruction, from this pose.
  Recompile over the same world state and return the new tour.

Every call reuses the bench's engine and phase order, one stop at a time.
Two differences: a revised instruction replaces the tour from the
vehicle's pose, and its compile continues the live Reasoners under the
mission's concept union; a recompile with no Reasoner alive adds its union
to the segmenter's concepts. Rows and the manifest land as the bench's do, so
``run_report`` reads a flight root (a sortie that flew only some missions
needs ``--allow-partial``).
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from benchmarks.citynav import episodes as _episodes
from benchmarks.citynav.dataset import load_split, parse_episode
from benchmarks.citynav.paths import rgbd_dir, split_path, tiles_dir
from benchmarks.citynav.run import record
from benchmarks.citynav.run.adjudicate import judge_after_replay
from benchmarks.citynav.run.config import compacting_roles, load_config
from benchmarks.citynav.run.episode import EpisodeState, build_compiler
from benchmarks.citynav.run.episode_setup import (
    clamp_altitude,
    load_block_graph,
    sensor_description,
    start_engine,
)
from benchmarks.citynav.run.finish import preflight_abort_rec, score_row
from benchmarks.citynav.run_manifest import build_manifest
from worlds.llm.endpoint_spec import discover_and_install
from worlds.search.llm.compactor import refuse_budgets_past
from worlds.llm.http import episode_usage
from worlds.perception.frame_observation import live_observation
from worlds.perception.geolocate import TileFrame
from worlds.perception.observation import crop_observation
from worlds.perception.ortho.detection_stamping import project_and_stamp_ortho_detections
from worlds.perception.ortho.ground_level import GROUND_LEVEL
from worlds.perception.sam.detect_client import SamServerOutage
from worlds.perception.sensor_spec import resolve_sensor
from worlds.search import SearchLoop
from worlds.search.feature_tour import FeatureTour, apply_judge_extension
from worlds.search.reasoning.errors import BlockAssetError, CompileInfraError

log = logging.getLogger(__name__)

#: The transcript the console renders and ``conversation.jsonl`` holds.
CONVERSATION_JSONL = "conversation.jsonl"
#: How often the segmenter is asked again when its server is out, and how
#: long between asks; a vehicle holds its pose meanwhile.
SAM_RETRIES = 3
SAM_RETRY_S = 5.0


@dataclass(frozen=True)
class Stop:
    """One stop to fly: where, how high, and which way to face."""

    stop_id: str
    xy: tuple[float, float]
    z: float
    heading_deg: float


@dataclass(frozen=True)
class Tour:
    """The stops still to fly, from the vehicle's next one."""

    turn: int
    stops: list[Stop]

    def as_json(self) -> dict[str, Any]:
        return asdict(self)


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
        out: dict[str, Any] = {"event": self.kind, **(self.tour.as_json() if self.tour else {})}
        if self.kind == "commit":
            out.update(fid=self.fid, name=self.name, xy=list(self.xy or ()), commit_path=self.commit_path)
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
    ground_z: float
    #: The height the tour is flown at, from the config: a stop that names no
    #: height of its own flies here, wherever the vehicle happens to be.
    cruise_z: float = 0.0
    feature_tour: FeatureTour = field(default_factory=FeatureTour.empty)
    frame_counter: int = 0
    #: The stop whose frame is in the graph, as ``(tour_turn, cursor)``: a
    #: station's retry of a stop that failed after the fold folds nothing.
    folded: tuple[int, int] | None = None
    turns: int = 0
    #: The last compile turn landed or restored; each compile lands the next.
    last_turn: int = -1
    #: The turn the tour's stops were read from.
    tour_turn: int = 0
    #: Reasoners the transport lost in the last compile.
    reasoners_lost_to_transport: int = 0
    t_start: float = field(default_factory=time.monotonic)
    log_handler: logging.Handler | None = None
    commit: tuple[str, str, tuple[float, float], str] | None = None

    @property
    def toured(self) -> bool:
        """The mission has a tour: a compile produced stops, or a restored
        turn carried them."""
        return bool(self.feature_tour.viewpoints)


def unloadable_block_line(exc: BlockAssetError) -> str:
    """One line for a block that cannot load: the block and its fault, where
    bakes are read from, and what bakes the Roble twin."""
    return (f"{exc} (bakes are read from $SEARCH_CITYNAV_TILES={tiles_dir()}; "
            "the Roble twin is baked by scripts/bake_stanford.sh)")


def bearing_deg(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Heading from ``a`` to ``b``: 0 north, clockwise positive."""
    return math.degrees(math.atan2(b[0] - a[0], b[1] - a[1])) % 360.0


class FlightHarness:
    """The engine, warm, flying one mission at a time: construction pays
    the cold start (config, discovery, compiler, manifest) once."""

    def __init__(self, config_path: str | Path, out_root: str | Path, *, split: str = "stanford_paper") -> None:
        self.config_path = Path(config_path)
        self.out_root = Path(out_root)
        self.out_root.mkdir(parents=True, exist_ok=True)
        self.cfg = load_config(str(self.config_path))
        self.spec = discover_and_install()
        refuse_budgets_past(self.spec, compacting_roles(self.cfg))
        self.compiler = build_compiler(self.cfg)
        self.split = split
        self.catalog = load_catalog(split)
        build_manifest(
            out_root=self.out_root, config_path=self.config_path, split=split,
            sample_seed=0, sample_offset=0, limit=0,
            episode_ids=[m["episode_id"] for m in self.catalog],
            sensor_description=sensor_description(self.cfg), cfg=self.cfg,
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
        heading_deg: float = 0.0,
        episode_id: str | None = None,
        target_xy: tuple[float, float] | None = None,
    ) -> None:
        """Open a mission at the launch pose, up to but not including the
        compile. :meth:`start` compiles; :meth:`resume` restores one."""
        if self.mission is not None:
            raise RuntimeError(f"mission {self.mission.mission_id} is open; end it first")
        assets, graph = load_block_graph(map_name)
        mission_id = episode_id or f"{map_name}::adhoc"
        workdir = record.mint_workdir(self.out_root, mission_id)
        (workdir / "flight").mkdir(parents=True, exist_ok=True)
        os.environ["SEARCH_COMPILE_WORKDIR"] = str(workdir)
        self.compiler.workdir = workdir
        handler = logging.FileHandler(workdir / "run.log")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-5s %(name)s: %(message)s"))
        logging.getLogger().addHandler(handler)
        try:
            ground = float(GROUND_LEVEL.get(map_name, 0.0))
            # The tour is compiled and flown at the config's cruise.
            cruise_z = clamp_altitude(self.cfg.altitude_m, ground, self.cfg)
            engine = start_engine(
                cfg=self.cfg, start_xy=start_xy, assets=assets, graph=graph, compiler=self.compiler,
                start_alt_m=cruise_z, ground_z_m=ground, grow_concepts=True,
            )
            state = engine.state
            state.heading_deg = float(heading_deg)

            self.mission = _Mission(
                mission_id=mission_id, map_name=map_name, instruction=instruction, workdir=workdir,
                target_xy=(float(target_xy[0]), float(target_xy[1])) if target_xy else None,
                assets=assets, graph=graph, state=state, perception=engine.perception,
                search_loop=engine.search_loop, tile_frame=engine.tile_frame,
                ground_z=ground, cruise_z=cruise_z, log_handler=handler,
            )
        except BaseException:
            logging.getLogger().removeHandler(handler)
            handler.close()
            raise
        log.info("mission %s: %r from %s (cruise z=%.1f)", mission_id, instruction, state.pose_xy, cruise_z)
        self._say("instruction", instruction)

    def start(self, **kw) -> Tour:
        """Open a mission at the launch pose and compile the instruction.

        Returns the tour to fly; an empty one means no Reasoner grounded a
        stop, and :meth:`end` lands the row (a revision may still compile
        one). A compile that raises closes
        the mission, and no row lands.
        """
        self._open_mission(**kw)
        try:
            self._compile(kw["instruction"], first=True)
        except BaseException:
            self._close()
            raise
        return self.remaining()

    def resume(self, src_workdir: str | Path, **kw) -> Tour:
        """Open a mission and restore a prior compile's concept union and
        tour (``compile/turn_<NNNN>/`` under ``src_workdir``) instead of
        paying for one. The mission writes only into its own workdir; a
        restore that raises closes it, and no row lands.
        """
        src = Path(src_workdir)
        self._open_mission(**kw)
        m = self._open()
        try:
            summary = m.search_loop.restore_from_workdir(src, instruction=kw["instruction"])
            # The tour is the restored turn's own.
            m.feature_tour = FeatureTour.from_tour_json(src, turn=summary["turn"])
            m.last_turn = m.tour_turn = int(summary["turn"])
        except BaseException:
            self._close()
            raise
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
            z = clamp_altitude(z, m.ground_z, self.cfg)
            heading = float(vp.heading_deg) if vp.heading_deg is not None else bearing_deg(prev, vp.xy)
            stops.append(Stop(stop_id=str(vp.fid), xy=(float(vp.xy[0]), float(vp.xy[1])), z=z, heading_deg=heading))
            prev = vp.xy
        return Tour(turn=m.tour_turn, stops=stops)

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

        obs = self._observe(frame_rgb, frame_corners_xy)
        detections = self._detect(obs)
        if m.folded != (m.tour_turn, cursor):
            tracked = project_and_stamp_ortho_detections(
                detections, rgb=obs.rgb,
            )
            sl.update_perception(
                step_idx=k, pose_xy=m.state.pose_xy,
                detections=detections, projected_masks=tracked,
                frame_rgb=np.asarray(obs.rgb),
                view_corners=obs.ortho_view_corners_xy,
            )
            m.folded = (m.tour_turn, cursor)
        m.state.belief_snapshot = sl.snapshot()

        # The stop's questions ride on the stop, a Judge's appended stop's
        # included, as in the bench.
        prep = sl.advance_at_stop_prep(
            stop_id=str(vp.fid), pose_xy=m.state.pose_xy, alt_m=m.state.altitude_m,
            heading_deg=m.state.heading_deg, observations=list(vp.observations), step_idx=k,
            operator_intel=m.instruction, frame_idx=k,
        )
        alive = sl.alive_reasoner_ids()
        replies: dict[int, Any] = {}
        for rid in alive:
            reply, _packet = sl.advance_at_stop_reasoner_for_rid(rid=rid, prep_record=prep)
            if reply is not None:
                replies[rid] = reply
        sl.advance_at_stop_finalize(
            prep_record=prep, replies_by_rid=replies, workdir=str(m.workdir),
        )
        self._say_stop(vp.fid, detections, prep.observations_with_verdicts)

        # Completed: the stop is a visit (a station's retry of a failed one is not).
        m.state.record_visit()
        m.frame_counter += 1
        m.feature_tour.cursor = cursor + 1
        if m.feature_tour.cursor < len(m.feature_tour.viewpoints):
            return Decision("next", tour=self.remaining())
        return self._judge()

    def end(self, reason: str = "commit", pose: dict[str, float] | None = None) -> dict:
        """Close the mission and land its row. ``pose`` is where the vehicle
        ended, the row's ``final_pos_xy``: it closes the track and is no
        stop. A mission ended with no commit runs the Judge's forced schema
        first, as the bench does (``judge_after_replay``), unless ``reason``
        is ``"abort"``: a transport loss there lands the row with nothing
        committed, and any other fault closes the mission and raises. A
        mission no compile gave a tour runs no Judge: its row is the bench's
        pre-flight abort.
        """
        m = self._open()
        sl = m.search_loop
        if pose:
            self._set_pose(pose)
        snap = sl.snapshot()
        lost_judge_path = None
        if reason != "abort" and m.toured:
            m.state.belief_snapshot = snap
            try:
                lost_judge_path = judge_after_replay(search_loop=sl, state=m.state)
            except BaseException:
                self._close()
                raise
            snap = m.state.belief_snapshot
            if snap.confirmed_target_xy is not None and m.commit is None:
                self._note_commit(snap)
        rec = self._row(snap, reason)
        if lost_judge_path is not None:
            rec["commit_path"] = lost_judge_path
        landed = record.write_attempt(rec, workdir=m.workdir, out_root=self.out_root, status=_episodes.STATUS_OK)
        self._say("ended", f"{reason}: commit={landed.get('commit_fid')} via {landed.get('commit_path')}")
        self._close()
        return landed

    # -- internals ---------------------------------------------------------

    def _close(self) -> None:
        """Close the open mission without a row: its log handler goes."""
        m = self._open()
        if m.log_handler is not None:
            logging.getLogger().removeHandler(m.log_handler)
            m.log_handler.close()
        self.mission = None

    def _open(self) -> _Mission:
        if self.mission is None:
            raise RuntimeError("no mission is open")
        return self.mission

    def _set_pose(self, pose: dict[str, float]) -> None:
        m = self._open()
        m.state.pose_xy = (float(pose["x"]), float(pose["y"]))
        if pose.get("z") is not None:
            m.state.altitude_m = clamp_altitude(pose["z"], m.ground_z, self.cfg)
        if pose.get("heading_deg") is not None:
            m.state.heading_deg = float(pose["heading_deg"]) % 360.0

    def _compile(self, text: str, *, first: bool) -> None:
        m = self._open()
        sl = m.search_loop
        seq = m.last_turn = m.last_turn + 1
        t0 = time.perf_counter()
        try:
            result = sl.update_compile(
                step_idx=seq, pose_xy=m.state.pose_xy, altitude_m=m.state.altitude_m,
                heading_deg=m.state.heading_deg, instruction=text, delta=not first,
            )
        except CompileInfraError as exc:
            self._say("compile", f"turn {seq} failed on infrastructure: {exc}")
            raise
        m.reasoners_lost_to_transport = len(((result or {}).get("ensemble") or {}).get("lost_to_transport_rids") or [])
        m.state.belief_snapshot = sl.snapshot()
        wall = time.perf_counter() - t0
        tour_path = m.workdir / "compile" / f"turn_{seq:04d}" / "tour.json"
        n_stops = 0
        if tour_path.is_file():
            n_stops = len(json.loads(tour_path.read_text()).get("stops") or [])
        if sl.state.last_intel_text == text:
            # The engine re-armed the Reasoners with ``text``; the mission flies under it.
            m.instruction = text
        if n_stops == 0:
            # ``from_tour_json`` would fall back to an older turn; a first
            # turn with no stops is an empty tour, a later one keeps the
            # tour being flown.
            if first:
                m.feature_tour = FeatureTour.empty()
            stands = "the tour stands" if m.feature_tour.viewpoints else "no tour"
            self._say("compile", f"turn {seq}: no stops resolved in {wall:.0f} s; {stands}")
            return
        m.feature_tour = FeatureTour.from_tour_json(m.workdir)
        m.feature_tour.cursor = 0
        m.tour_turn = seq
        m.turns += 1
        stops = ", ".join(str(vp.fid) for vp in m.feature_tour.viewpoints)
        self._say("compile", f"turn {seq}: {n_stops} stops in {wall:.0f} s: {stops}")

    def _observe(self, frame_rgb: np.ndarray | None, frame_corners_xy: list | None):
        m = self._open()
        cfg = self.cfg
        if frame_rgb is None:
            obs = crop_observation(
                m.state.pose_xy,
                altitude_m=m.state.altitude_m,
                rgbd_dir=rgbd_dir(), map_name=m.map_name,
                rgb_upscale_px=cfg.rgb_upscale_px, tile=m.tile_frame,
            )
        else:
            obs = live_observation(
                frame_rgb, pose_xy=m.state.pose_xy, altitude_m=m.state.altitude_m,
                yaw_deg=float(m.state.heading_deg), sensor=resolve_sensor(cfg.sensor),
                ground_z_m=m.ground_z, tile=m.tile_frame,
                corners_xy=frame_corners_xy,
                upscale_px=cfg.rgb_upscale_px,
            )
        return obs

    def _detect(self, obs) -> list:
        m = self._open()
        for attempt in range(1, SAM_RETRIES + 1):
            try:
                return m.perception.detect(obs)
            except SamServerOutage as exc:
                if attempt == SAM_RETRIES:
                    raise
                log.warning("segmenter out (%s); holding %.0f s before asking again", exc, SAM_RETRY_S)
                time.sleep(SAM_RETRY_S)

    def _judge(self) -> Decision:
        m = self._open()
        sl = m.search_loop
        decision = sl.judge_tour_end(operator_intel=m.instruction, workdir=str(m.workdir))
        m.state.belief_snapshot = sl.snapshot()
        if decision is None:
            self._say("judge", "no reasoner grounds a target; ending without a commit")
            return Decision("ended", row=self.end("no_commit"))
        if decision.get("terminal") == "request_second_pass":
            # The Judge's request names only objects the graph places.
            asked = decision["viewpoints_to_revisit"]
            b = m.assets.bounds
            apply_judge_extension(
                search_loop=sl, feature_tour=m.feature_tour, viewpoints=asked,
                bounds_tuple=(float(b.x_min), float(b.y_min), float(b.x_max), float(b.y_max)),
                cell_size_m=float(m.assets.cell_size_m),
            )
            self._say("judge", f"second pass: {len(asked)} more stops ({decision.get('reason', '')})")
            return Decision("tour", tour=self.remaining())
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
        name = (node.name or node.class_name) if node else fid
        m.commit = (fid, str(name), xy, commit_path)
        self._say("commit", f"{fid} ({name}) at ({xy[0]:.1f}, {xy[1]:.1f}) via {commit_path}")
        return m.commit

    def _row(self, snap, reason: str) -> dict:
        """The mission's row: scored like a bench episode's
        (``finish.score_row``) when the mission names a target, on the track
        the vehicle flew, or as its pre-flight abort (``preflight_abort_rec``)
        when no tour was compiled or restored; the stops it observed, how
        many compiles gave it a tour, and how the mission ended beside it."""
        m = self._open()
        final_xy = (float(m.state.pose_xy[0]), float(m.state.pose_xy[1]))
        visits = [(float(p[0]), float(p[1])) for p in m.state.visited_xy] or [final_xy]
        # The visits open at the launch pose; every later one is a stop. The
        # pose the vehicle ended at closes the track.
        steps = max(0, len(visits) - 1)
        track = visits if visits[-1] == final_xy else [*visits, final_xy]
        committed = snap.confirmed_target_xy
        pred_xy = (float(committed[0]), float(committed[1])) if committed is not None else final_xy
        episode = SimpleNamespace(episode_id=m.mission_id, map_name=m.map_name, target_xy=m.target_xy,
                                  start_xy=visits[0])
        if m.target_xy is not None and not m.toured:
            rec = preflight_abort_rec(cfg=self.cfg, episode=episode,
                                      reasoners_lost_to_transport=m.reasoners_lost_to_transport)
        elif m.target_xy is not None:
            rec = score_row(
                cfg=self.cfg, episode=episode,
                track=track, pred_xy=pred_xy, steps_taken=steps,
                detected_nodes=sum(1 for n in m.graph.nodes.values() if n.provenance == "detected"),
            )
        else:
            rec = {
                "episode_id": m.mission_id, "map_name": m.map_name, "final_pos_xy": list(final_xy),
                "visited_xy": [list(p) for p in track],
                "metrics": {"steps_taken": steps},
                "llm_usage": episode_usage(clear=True),
            }
        rec["metrics"].update(turns=m.turns, ended_by=reason,
                              wall_s=round(time.monotonic() - m.t_start, 2))
        return rec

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
            label = d.label or "?"
            labels[label] = labels.get(label, 0) + 1
        seen = ", ".join(f"{k} x{v}" for k, v in sorted(labels.items(), key=lambda kv: -kv[1])[:8]) or "nothing"
        lines = [f"stop {fid}: segmented {seen}"]
        for o in observations:
            # ``advance_at_stop_prep`` pairs each observation with its verdict
            # record, empty when the Examiner graded nothing there.
            v = o["verdict"]
            if "predicates_passed" not in v:
                continue
            lines.append(
                f"examiner {v['candidate_fid']} ({v['n_crops']} crops, {v['confidence']:.2f}): "
                f"PASS {v['predicates_passed']} FAIL {v['predicates_failed']} "
                f"UNKNOWN {v['predicates_unknown']}"
            )
        self._say("stop", "\n".join(lines))


def load_catalog(split: str) -> list[dict[str, Any]]:
    """The mission set a station lists: one entry per row."""
    rows = load_split(split_path(split))
    out: list[dict[str, Any]] = []
    for i, row in enumerate(rows):
        ep = parse_episode(row, row_index=i)
        out.append(
            {
                "episode_id": ep.episode_id,
                "instruction": ep.description,
                "map": ep.map_name,
                "start_xy": list(ep.start_xy),
                "target_xy": list(ep.target_xy),
            }
        )
    return out
