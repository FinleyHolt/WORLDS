"""Per-episode search loop: the engine between the compile and the commit.

``SearchLoop`` owns one episode's state (``loop_state.py``) and the lock
over it, and is the entry point for every stage of Algorithm 1 that the
CityNav runner (``benchmarks/citynav/run/episode.py``) and the flight harness
(``benchmarks/flight/harness.py``) drive. Each stage's logic lives in a
module named for it; the loop hands it the state, the lock, its config and
endpoint, and the readings of the map frame it needs (where a graph object
stands in the world):

  lines 1-5    ``update_compile`` (``delta=True`` on a follow-on turn) runs the compile
               (``reasoning/compiler.py``) and arms the kept Reasoners for
               the stops (``compile_turn.py``); ``restore_from_workdir``
               arms them from a recorded compile instead (``resume.py``).
  line 8       ``update_perception`` folds a stop's detections into the
               graph and keeps its frame and masks (``perception_fold.py``).
  lines 9-10   ``advance_at_stop_prep`` grades the stop: the Examiner on its
               marked views and the graph's deterministic checks
               (``examination.py``, ``examiner_marks.py``);
               ``advance_at_stop_reasoner_for_rid`` runs each Reasoner's
               round and ``advance_at_stop_finalize`` folds the rankings
               and writes the stop's records (``stop_round.py``).
  lines 11-15  ``judge_tour_end`` runs the Judge, commits a graph object or
               requests another pass, and falls down the ladder when the
               Judge names nothing that grounds (``adjudication.py``).

``snapshot()`` returns the commit at any point.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from worlds.search import (
    adjudication,
    compile_turn,
    examination,
    examiner_marks,
    perception_fold,
    resume,
    stop_round,
)
from worlds.search.loop_state import (
    SearchLoopConfig,
    SearchSnapshot,
    StopPrep,
    _State,
)
from worlds.perception.geolocate import TileFrame
from worlds.search.reasoning.compiler import WorldsCompiler
from worlds.sws.spatial import cell_centre_xy
from worlds.search.protocol import RobotPose


log = logging.getLogger(__name__)


class SearchLoop:
    """One episode's search: the compile, the stops' grading, the Judge."""

    def __init__(
        self,
        cfg: SearchLoopConfig,
        tile: TileFrame,
        *,
        tile_name: str,
        base_features: dict,
        compiler: WorldsCompiler,
        sam_concept_setter: Callable[[list[str]], None] | None = None,
        ortho_ground_z_m: float,
    ):
        self._cfg = cfg
        self._tile = tile
        self._tile_origin_xy = (float(tile.x_min), float(tile.y_min))
        self._tile_name = tile_name
        self._base_features = base_features
        self._compiler = compiler
        self._sam_concept_setter = sam_concept_setter
        # Upstream ground datum (m) the viewpoint picker sizes view squares by.
        self._ortho_ground_z_m = ortho_ground_z_m
        # World-space tracker (UCMCTrack core): a stable cross-frame
        # ``track_id`` per detection, so repeat sightings collapse.
        from worlds.perception.world_tracker import (
            WorldTracker,
            WorldTrackerConfig,
        )

        self._world_tracker = WorldTracker(WorldTrackerConfig())
        self._state: _State | None = None
        # A stop round runs the Examiner and each Reasoner on its own thread
        # (``benchmarks/citynav/run/stop_round.py``), so every public reader
        # and mutator of ``_State`` takes this lock; reentrant because locked
        # methods call each other.
        self._lock = threading.RLock()
        # Rounds of one Reasoner serialise (one transcript); different
        # Reasoners run concurrently.
        self._reasoner_locks: dict[int, threading.Lock] = {}

    # ------------------------------------------------------------------ #
    # Lifecycle and the state the runner reads
    # ------------------------------------------------------------------ #

    def start(self, *, graph) -> None:
        """Begin an episode over ``graph``, the block's Structured World State
        that detections are upserted into. Call before anything else."""
        from worlds.search.reasoning.examiner_agent import ExaminerMemory

        self._state = _State(runtime_graph=graph)
        self._state._examiner_memory = ExaminerMemory()

    @property
    def state(self) -> _State:
        """The per-episode ``_State``; raises before :meth:`start`."""
        if self._state is None:
            raise RuntimeError("SearchLoop.start must be called before update.")
        return self._state

    @property
    def runtime_graph(self):
        """The live runtime ObjectGraph detections are upserted into."""
        return self.state.runtime_graph

    def snapshot(self) -> SearchSnapshot:
        """The commit so far, read under the lock."""
        with self._lock:
            s = self.state
            return SearchSnapshot(
                locked_detection_id=s.locked_detection_id,
                confirmed_target_xy=s.confirmed_target_xy,
            )

    def alive_reasoner_ids(self) -> list[int]:
        """The alive Reasoners' ids, ascending."""
        with self._lock:
            return sorted(self.state.reasoner_alive_rids)

    @property
    def judge_max_extensions(self) -> int:
        """How many second passes the Judge may request before it must commit."""
        return int(self._cfg.judge_max_extensions)

    def spend_judge_extensions(self) -> None:
        """Mark every Judge extension used, so the next :meth:`judge_tour_end`
        may only commit."""
        with self._lock:
            self.state.judge_extension_count = max(
                self.state.judge_extension_count, self.judge_max_extensions
            )

    # ------------------------------------------------------------------ #
    # The map frame: where a graph object stands in the world
    # ------------------------------------------------------------------ #

    @property
    def _cell_size_m(self) -> float:
        """Tile-grid cell size in metres."""
        return float(self._tile.cell_size_m)

    def _grid_centroid_to_world_xy(
        self, centroid: object
    ) -> tuple[float, float] | None:
        """World XY (m) of a ``(row, col)`` grid centroid, fractional or not;
        ``None`` when ``centroid`` is not a pair of numbers."""
        if not isinstance(centroid, (list, tuple)) or len(centroid) != 2:
            return None
        try:
            row, col = float(centroid[0]), float(centroid[1])
        except (TypeError, ValueError):
            return None
        return cell_centre_xy(row, col, self._tile_origin_xy, self._cell_size_m)

    def _world_xy_for_node_locked(self, target_fid: str) -> tuple[float, float] | None:
        """World XY of a graph node's centroid, or ``None`` when the graph
        does not hold ``target_fid``. Caller holds the lock."""
        node = self.state.runtime_graph.nodes.get(target_fid)
        if node is None:
            return None
        return self._grid_centroid_to_world_xy(node.centroid)

    def _legal_target_fids_locked(self) -> set[str]:
        """Every fid the runtime graph grounds, detections included (the OSM
        prior never carries a car). Caller holds the lock."""
        nodes = self.state.runtime_graph.nodes
        return {
            fid
            for fid in list(nodes)
            if self._world_xy_for_node_locked(fid) is not None
        }

    def world_xy_for_node(self, target_fid: str) -> tuple[float, float] | None:
        """:meth:`_world_xy_for_node_locked` under the lock."""
        with self._lock:
            return self._world_xy_for_node_locked(target_fid)

    # ------------------------------------------------------------------ #
    # Algorithm 1 lines 1-5: the compile, and the Reasoners it arms
    # (compile_turn.py, resume.py)
    # ------------------------------------------------------------------ #

    def should_compile(self, instruction: str) -> bool:
        """True when ``instruction`` has not been compiled yet: pre-flight,
        or a new intel report."""
        with self._lock:
            last = self.state.last_intel_text
        return last is None or last != instruction

    def update_compile(
        self,
        *,
        step_idx: int,
        pose_xy: tuple[float, float],
        altitude_m: float,
        heading_deg: float,
        instruction: str,
        delta: bool = False,
    ) -> dict | None:
        """Run the compile, push the concept union to the segmenter and arm
        the Reasoners for the stops (:func:`compile_turn.arm_reasoners`).

        Returns the compiler's result, or ``None`` when :meth:`should_compile`
        declines. ``delta=True`` is the flight harness's follow-on intel turn
        and bypasses that gate. An exception raises out, and
        ``errors.is_infra_fault`` decides whether it is the infrastructure's
        or the method's. The compile runs outside the lock.
        """
        if not delta and not self.should_compile(instruction):
            return None
        ci = compile_turn.compiler_input(
            self.state,
            tile=self._tile,
            base_features=self._base_features,
            tile_name=self._tile_name,
            ortho_ground_z_m=self._ortho_ground_z_m,
            instruction=instruction,
            pose_xy=pose_xy,
            altitude_m=altitude_m,
            heading_deg=heading_deg,
            step_idx=step_idx,
        )
        # A delta turn continues the live Reasoners' conversations with the
        # new intel; with none armed it is a fresh compile.
        reuse = compile_turn.delta_reuse(self.state) if delta else None
        if reuse is not None:
            reasoners_by_rid, plans_by_rid = reuse
            with self._lock:
                union = list(self.state.sam_concepts)
            result = self._compiler.compile(
                ci,
                reuse_reasoners=reasoners_by_rid,
                reuse_plans=plans_by_rid,
                delta_intel=instruction,
                sam_concept_union=union,
            )
        else:
            if delta:
                log.info(
                    "follow-on delta: no live reasoners armed; falling "
                    "back to a fresh compile"
                )
            result = self._compiler.compile(ci)
        with self._lock:
            self.state.sam_concepts = list(result.get("sam_concepts_union") or [])
            if self._sam_concept_setter is not None:
                self._sam_concept_setter(self.state.sam_concepts)
            compile_turn.arm_reasoners(self.state, result, instruction=instruction)
        return result

    def restore_from_workdir(
        self,
        src_workdir: "Path | str",
        *,
        instruction: str,
    ) -> dict:
        """Arm the Reasoners from a prior run's recorded compile instead of
        compiling again (:func:`resume.restore_from_workdir`). Call after
        :meth:`start`."""
        if self._state is None:
            raise RuntimeError("SearchLoop.start must be called before restore.")
        return resume.restore_from_workdir(
            self._state,
            self._lock,
            src_workdir,
            instruction=instruction,
            endpoint=self._compiler,
            examiner_enabled=self._cfg.examiner_enabled,
            sam_concept_setter=self._sam_concept_setter,
        )

    # ------------------------------------------------------------------ #
    # Algorithm 1 line 8: a stop's perception into the graph
    # (perception_fold.py)
    # ------------------------------------------------------------------ #

    def update_perception(
        self,
        *,
        step_idx: int,
        pose_xy: tuple[float, float],
        detections: list,
        projected_masks: dict[int, object],
        frame_rgb: np.ndarray,
        view_corners: tuple,
    ) -> None:
        """Fold one stop's detections into the graph and keep its frame,
        view square and masks for its grading (:func:`perception_fold.fold_stop`)."""
        with self._lock:
            perception_fold.fold_stop(
                self.state,
                tracker=self._world_tracker,
                step_idx=step_idx,
                pose_xy=pose_xy,
                detections=detections,
                projected_masks=projected_masks,
                bounds_min=self._tile_origin_xy,
                cell_size_m=self._cell_size_m,
                frame_rgb=frame_rgb,
                view_corners=view_corners,
            )

    # ------------------------------------------------------------------ #
    # Algorithm 1 lines 9-10: a stop's grading, the Examiner and the
    # graph's checks (examination.py, examiner_marks.py), then every
    # Reasoner's round (stop_round.py)
    # ------------------------------------------------------------------ #

    def advance_at_stop_prep(
        self,
        *,
        stop_id: str,
        pose_xy: tuple[float, float],
        alt_m: float,
        heading_deg: float,
        observations: list[dict],
        step_idx: int,
        operator_intel: str = "",
        frame_idx: int,
        cancel_event: threading.Event | None = None,
    ) -> "StopPrep":
        """A stop's shared prep: the Examiner's verdicts, the sweep, and the
        tool context every Reasoner's round reads.

        Called once per stop, in tour order, so its state writes never race.
        ``cancel_event`` is set by the caller when the round closes (the
        sweep's deadline); after that the prep writes nothing. ``None`` is a
        round that never closes.
        """
        cancel_event = cancel_event or threading.Event()
        # The drone hovers over the stop: Inspect measures from_drone from it.
        pose = RobotPose(x=float(pose_xy[0]), y=float(pose_xy[1]), z=float(alt_m),
                         yaw_deg=float(heading_deg))
        # One Examiner call per observation; the no-Examiner arm
        # (``configs/abl/no_examiner.yaml``) pairs each with an empty verdict.
        verdicts = examination.examine_stop(
            self.state,
            self._lock,
            cfg=self._cfg,
            endpoint=self._compiler,
            world_xy=self._world_xy_for_node_locked,
            marked_views=self._build_examiner_crops_locked,
            tool_ctx=lambda: self._tool_ctx(pose),
            stop_id=stop_id,
            observations=observations,
            operator_intel=operator_intel,
            frame_idx=frame_idx,
            step_idx=step_idx,
            cancel_event=cancel_event,
        ) if self._cfg.examiner_enabled else []

        # The graph's deterministic checks of every alive Reasoner's leaves.
        examination.sweep_stop(
            self.state,
            self._lock,
            frame_idx=int(frame_idx),
            cancel_event=cancel_event,
            world_xy=self.world_xy_for_node,
        )

        observations_with_verdicts = stop_round.pair_with_verdicts(observations, verdicts)

        with self._lock:
            ctx = self._tool_ctx(pose)
            sweep_records_seen = len(self.state.cross_pollinate_records)

        return StopPrep(
            stop_id=stop_id,
            step_idx=int(step_idx),
            frame_idx=int(frame_idx),
            pose_xy=(float(pose_xy[0]), float(pose_xy[1])),
            alt_m=float(alt_m),
            heading_deg=float(heading_deg),
            observations_with_verdicts=observations_with_verdicts,
            ctx=ctx,
            sweep_records_seen=sweep_records_seen,
        )

    def _build_examiner_crops_locked(
        self,
        *,
        target_fid: str,
        frame_idx: int,
    ) -> list[tuple[str, bytes]]:
        """The Examiner's marked views of ``target_fid`` at stop ``frame_idx``
        (:func:`examiner_marks.marked_views`); ``[]`` when the stop has no
        perception record. Caller holds the lock."""
        record = self.state.perception_by_step.get(int(frame_idx))
        if record is None:
            return []
        return examiner_marks.marked_views(
            record,
            target_fid=target_fid,
            runtime_graph=self.state.runtime_graph,
            tile_origin_xy=self._tile_origin_xy,
            cell_size_m=self._cell_size_m,
            world_xy=self._world_xy_for_node_locked,
        )

    def _tool_ctx(self, pose: RobotPose):
        """The tool context at a stop: the live graph, the tile, and the
        drone's ``pose``, which Inspect's ``from_drone`` is measured from."""
        from worlds.search.llm.tools import ToolContext

        s = self.state
        cell_size_m = self._cell_size_m
        return ToolContext(
            features=self._base_features,
            graph=s.runtime_graph,
            tile_name=self._tile_name,
            tile_origin_xy=self._tile_origin_xy,
            cell_size_m=cell_size_m,
            robot_pose=pose,
            tool_result_cache=None,
            tool_cache_counters=None,
        )

    def advance_at_stop_reasoner_for_rid(
        self,
        *,
        rid: int,
        prep_record: "StopPrep",
        cancel_event: threading.Event | None = None,
    ) -> tuple[Any | None, str | None]:
        """Reasoner ``rid``'s round at the stop ``prep_record`` describes
        (:func:`stop_round.reasoner_round`), returning ``(reply, packet)``.

        ``cancel_event`` is set by the caller when the round closes; a round
        it interrupts is undone. ``None`` is a round that never closes.
        """
        return stop_round.reasoner_round(
            self.state,
            self._lock,
            rid=rid,
            prep=prep_record,
            cancel_event=cancel_event or threading.Event(),
            reasoner_lock=lambda: self._reasoner_locks.setdefault(int(rid), threading.Lock()),
            cfg=self._cfg,
            legal_targets=self._legal_target_fids_locked,
            world_xy=self._world_xy_for_node_locked,
        )

    def advance_at_stop_finalize(
        self,
        *,
        prep_record: "StopPrep",
        alive_rids: list[int],
        replies_by_rid: dict[int, Any],
        workdir: Path | str,
    ) -> None:
        """Fold the stop's replies into the state and write its records
        (:func:`stop_round.finalize_stop`). Called once per stop, in tour
        order, after all of its Reasoner rounds."""
        stop_round.finalize_stop(
            self.state,
            self._lock,
            prep=prep_record,
            alive_rids=alive_rids,
            replies_by_rid=replies_by_rid,
            workdir=workdir,
        )

    # ------------------------------------------------------------------ #
    # Algorithm 1 lines 11-15: the Judge and the ladder below it
    # (adjudication.py)
    # ------------------------------------------------------------------ #

    def judge_tour_end(
        self,
        *,
        operator_intel: str = "",
        workdir: Path | str,
    ) -> dict[str, Any] | None:
        """One pass through the Judge and the ladder below it
        (:mod:`worlds.search.adjudication`). Returns one of:

          * ``{"terminal": "submit_final_target", "target_fid", ...}``, with
            the commit already locked onto the state;
          * ``{"terminal": "request_second_pass", "viewpoints_to_revisit",
            ...}``, listing only objects the graph places, for the runner to
            append (:func:`feature_tour.apply_judge_extension`);
          * ``{"terminal": "already_committed"}`` once a commit exists;
          * ``None`` only when no alive Reasoner carries a target that grounds.
        """
        return adjudication.judge_tour_end(
            self.state,
            self._lock,
            cfg=self._cfg,
            endpoint=self._compiler,
            world_xy=self.world_xy_for_node,
            place=self._grid_centroid_to_world_xy,
            operator_intel=operator_intel,
            workdir=workdir,
        )


__all__ = [
    "SearchLoop",
    "SearchLoopConfig",
    "SearchSnapshot",
]
