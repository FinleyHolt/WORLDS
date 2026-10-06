"""Per-episode search loop: the engine between the compile and the commit.

``SearchLoop`` owns one episode's state (``loop_state.py``) and the lock
over it, and is the entry point for every stage of Algorithm 1 that the
CityNav runner (``benchmarks/citynav/run/episode.py``) and the flight harness
(``benchmarks/flight/harness.py``) drive. Each stage's logic lives in a
module named for it; the loop hands it the state, the lock, its config and
endpoint, and the readings of the map frame it needs (where a graph object
stands in the world):

  lines 1-5    ``update_compile`` / ``update_compile_delta`` run the compile
               (``reasoning/compiler.py``) and arm the kept Reasoners for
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
import time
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
from worlds.search.compile_info import CompileTurnResult, build_compile_info
from worlds.search.loop_state import (
    SearchLoopConfig,
    SearchSnapshot,
    StopPrep,
    _State,
)
from worlds.search.reasoning.compiler import WorldsCompiler
from worlds.search.protocol import CompilerInput


log = logging.getLogger(__name__)


class SearchLoop:
    """One episode's search: the compile, the stops' grading, the Judge."""

    def __init__(
        self,
        cfg: SearchLoopConfig,
        world_state,  # WorldState
        *,
        tile_origin_xy: tuple[float, float],
        tile_name: str,
        base_features: dict,
        compiler: WorldsCompiler,
        sam_concept_setter: Callable[[list[str]], None] | None = None,
        ortho_ground_z_m: float | None = None,
    ):
        self._cfg = cfg
        self._world_state = world_state
        self._tile_origin_xy = (
            float(tile_origin_xy[0]),
            float(tile_origin_xy[1]),
        )
        self._tile_name = tile_name
        self._base_features = base_features
        self._compiler = compiler
        self._sam_concept_setter = sam_concept_setter
        # Per-block upstream ground datum for the viewpoint picker's
        # view-square sizing.
        self._ortho_ground_z_m = ortho_ground_z_m
        # World-space tracker (UCMCTrack-core, constant-position). Assigns
        # a stable cross-frame ``track_id`` to per-frame detections so
        # ``_find_track``'s primary exact-id match collapses duplicates
        # instead of the per-frame world-IoU re-id fallback. One
        # instance per episode (SearchLoop is per-episode).
        from worlds.perception.world_tracker import (
            WorldTracker,
            WorldTrackerConfig,
        )

        self._world_tracker = WorldTracker(WorldTrackerConfig())
        self._graph: object | None = None  # frozen prebake graph
        self._state: _State | None = None
        # Re-entrant lock so the runner can submit ``update_compile`` to a
        # worker thread while the main thread keeps calling
        # ``update_perception`` / ``snapshot``. Every public mutator +
        # reader of ``_State`` acquires this lock so the worker and main
        # thread serialise on shared state without data races. ``RLock``
        # because some locked methods call other locked methods.
        self._lock = threading.RLock()
        # Per-reasoner gate for the parallel compliant-parallel reasoner
        # rounds. Each
        # ``Reasoner`` carries its own conversation history; the lock
        # serialises rounds against the SAME reasoner (two concurrent
        # stop rounds cannot interleave through the same
        # reasoner) while letting DIFFERENT reasoners interleave freely
        # because their transcripts are independent. The dict is lazily
        # populated by ``_get_per_reasoner_lock``; the meta-lock guards
        # the dict mutation only. Non-reentrant per-rid locks so
        # accidental nested entry on the same thread surfaces as a
        # deadlock at the call site rather than silently corrupting
        # state.
        self._stop_round_per_reasoner_locks: dict[int, threading.Lock] = {}
        self._stop_round_locks_meta = threading.Lock()

    # ------------------------------------------------------------------ #
    # Lifecycle and the state the runner reads
    # ------------------------------------------------------------------ #

    def start(
        self,
        *,
        prebake_graph,
        runtime_graph,
    ) -> None:
        """Begin an episode: install the frozen prebake graph and a fresh
        mutable ``_State`` over ``runtime_graph``, with empty examiner
        memory. Must be called before any ``update_*`` / ``snapshot``."""
        from worlds.search.reasoning.examiner_agent import ExaminerMemory

        self._graph = prebake_graph
        self._state = _State(runtime_graph=runtime_graph)
        self._state._examiner_memory = ExaminerMemory()

    @property
    def state(self) -> _State:
        """The mutable per-episode ``_State``; raises if :meth:`start`
        has not run yet."""
        if self._state is None:
            raise RuntimeError("SearchLoop.start must be called before update.")
        return self._state

    @property
    def runtime_graph(self):
        """The live runtime ObjectGraph detections are upserted into."""
        return self.state.runtime_graph

    def snapshot(self) -> SearchSnapshot:
        """Return a read-only :class:`SearchSnapshot` of the commit, taken
        under the state lock."""
        with self._lock:
            s = self.state
            return SearchSnapshot(
                locked_detection_id=s.locked_detection_id,
                confirmed_target_xy=s.confirmed_target_xy,
                lock_step=s.lock_step,
                terminate_step=s.terminate_step,
            )

    def alive_reasoner_ids(self) -> list[int]:
        """The ids of the Reasoners still alive, ascending, read under the lock."""
        with self._lock:
            return sorted(self.state.reasoner_alive_rids or set())

    @property
    def judge_max_extensions(self) -> int:
        """How many ``request_second_pass`` returns the Judge may make before
        it must commit (``SearchLoopConfig.judge_max_extensions``)."""
        return int(self._cfg.judge_max_extensions)

    def spend_judge_extensions(self) -> None:
        """Count every Judge extension as used, so the next
        :meth:`judge_tour_end` offers only the forced-commit surface
        (``submit_final_target``). The runner calls it before the post-sweep
        forced choice; a flight calls it when a mission ends with no commit."""
        with self._lock:
            self.state.judge_extension_count = max(
                self.state.judge_extension_count, self.judge_max_extensions
            )

    # ------------------------------------------------------------------ #
    # The map frame: where a graph object stands in the world
    # ------------------------------------------------------------------ #

    @property
    def _cell_size_m(self) -> float:
        """Tile-grid cell size in metres, sourced from the WorldState's ``grid_domain``.

        This is the single source of truth for the
        ``centroid_grid → world_xy`` conversion used by the commit, the
        sweep and the Examiner's anchor context. The WorldState
        the engine is constructed with always carries a populated
        ``grid_domain`` (see ``benchmarks.citynav.run.episode``), so a
        missing ``grid_domain`` indicates a programming error rather
        than a runtime state to silently absorb, and this property raises
        instead of substituting a default. A silent ``5.0`` fallback would
        put ``confirmed_target_xy`` 2.5× off on the 2 m CityNav tiles.
        """
        gd = getattr(self._world_state, "grid_domain", None)
        if gd is None:
            raise AttributeError(
                "SearchLoop._world_state.grid_domain is None; cannot "
                "resolve cell_size_m. Construct WorldState with a "
                "populated GridDomain."
            )
        return float(gd.cell_size_m)

    def _grid_centroid_to_world_xy(
        self, centroid: object
    ) -> tuple[float, float] | None:
        """Convert a ``(row, col)`` grid centroid to world XY in metres.

        Returns ``None`` when ``centroid`` is not a 2-tuple of numbers.
        Reads ``cell_size_m`` from :attr:`_cell_size_m` (canonical) and
        the per-block frame origin from :attr:`_tile_origin_xy`.
        """
        if not isinstance(centroid, (list, tuple)) or len(centroid) != 2:
            return None
        try:
            row = int(centroid[0])
            col = int(centroid[1])
        except (TypeError, ValueError):
            return None
        cell = self._cell_size_m
        tx, ty = self._tile_origin_xy
        return (
            float(tx) + (col + 0.5) * cell,
            float(ty) + (row + 0.5) * cell,
        )

    def _world_xy_for_node_locked(self, target_fid: str) -> tuple[float, float] | None:
        """Resolve a fid to a world XY via its centroid.

        Caller MUST hold ``self._lock``. Tries the live runtime graph
        first, then the frozen prebake (prior) graph, so a pre-flight
        candidate still grounds when the runtime graph never carried
        that prior node. The prebake graph carries every OSM prior
        feature, so any fid the compiler bound from the prior resolves
        here. Returns ``None`` only when the fid is in
        neither graph or its centroid is missing.
        """
        s = self.state
        node = None
        rg = getattr(s, "runtime_graph", None)
        if rg is not None and hasattr(rg, "nodes"):
            node = rg.nodes.get(target_fid)
        if node is None and self._graph is not None and hasattr(self._graph, "nodes"):
            node = self._graph.nodes.get(target_fid)
        if node is None:
            return None
        return self._grid_centroid_to_world_xy(getattr(node, "centroid", None))

    def _legal_target_fids_locked(self) -> set[str]:
        """Every fid the runtime graph grounds. Caller MUST hold ``self._lock``.

        A detected object is a legal target: a car instruction is answered
        by a detected car, and the OSM prior never carries one. The
        harness checks only that a target CAN ground.
        """
        rg = getattr(self.state, "runtime_graph", None)
        nodes = getattr(rg, "nodes", None) or {}
        return {
            fid
            for fid in list(nodes)
            if self._world_xy_for_node_locked(fid) is not None
        }

    def world_xy_for_node(self, target_fid: str) -> tuple[float, float] | None:
        """Thread-safe public wrapper for :meth:`_world_xy_for_node_locked`."""
        with self._lock:
            return self._world_xy_for_node_locked(target_fid)

    # ------------------------------------------------------------------ #
    # Algorithm 1 lines 1-5: the compile, and the Reasoners it arms
    # (compile_turn.py, resume.py)
    # ------------------------------------------------------------------ #

    def should_compile(self, instruction: str) -> bool:
        """Return True iff the compile pipeline should fire for ``instruction``.

        The parse-compile pipeline is operator-NL-driven: it fires once
        on pre-flight (when the engine has never compiled, so
        ``last_intel_text is None``) and again only when a new intel
        report changes ``instruction``. Between compiles the runtime
        examiner + per-stop reasoner own commit decisions.
        """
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
        synthesize: bool = True,
    ) -> CompileTurnResult | None:
        """Run the parse-compile pass and arm the Reasoners for the stops.

        Returns a ``CompileTurnResult`` (``.info`` for the run log,
        ``.raw`` for per-turn receipt + log summary), or ``None`` when
        the gating predicate skips the call, or when a re-entrant call
        hits the back-pressure flag. A compile that raises raises out of
        here: a :class:`CompileInfraError` is the infrastructure's, any
        other exception the method's.

        Records ``last_target_noun`` / ``last_target_habitat`` from the
        receipt, pushes the concept union to the segmenter, and arms each
        Reasoner's persistent conversation, observations and question
        forest.

        Gating: the compile is operator-NL-driven. It fires iff
        ``should_compile(instruction)`` is True (pre-flight or new intel).
        Re-entrant calls that survive the runtime gate are dropped via
        ``_active_compile`` as defense-in-depth so the worker thread
        cannot overlap a running compile.

        The engine lock is held for the duration of the compile so the
        worker thread does not race with main-thread ``update_perception``
        / ``snapshot`` calls. The gate and back-pressure flag are
        checked outside the lock so skipped calls return without
        contending.
        """
        s = self.state
        # Operator-NL gate: skip the compile entirely when the
        # instruction is unchanged from the last successful compile.
        # Returns ``None`` so the runner's drain logic treats it the
        # same as a back-pressure / failure no-op. A follow-on (delta)
        # turn always carries new intel, so it bypasses the gate.
        if not delta and not self.should_compile(instruction):
            return None
        # Quick lock to claim the compile slot. The lock is released
        # before the LLM call so perception/snapshot on the main thread
        # can keep cycling. Only the brief state mutations below
        # reacquire it.
        with self._lock:
            if s._active_compile:
                return None
            s._active_compile = True

        try:
            t_c0 = time.monotonic()
            result = None
            if delta:
                # Reuse the live persistent reasoners and feed them the new
                # intel. Falls through to a fresh compile when no reasoners
                # are armed.
                result = self._compile_delta(
                    instruction=instruction,
                    pose_xy=pose_xy,
                    altitude_m=altitude_m,
                    heading_deg=heading_deg,
                    step_idx=step_idx,
                    synthesize=synthesize,
                )
                if result is None:
                    log.info(
                        "follow-on delta: no live reasoners armed; falling "
                        "back to a fresh compile"
                    )
            if result is None:
                result = self._compile(
                    instruction=instruction,
                    pose_xy=pose_xy,
                    altitude_m=altitude_m,
                    heading_deg=heading_deg,
                    step_idx=step_idx,
                )
            with self._lock:
                # Push concept union into a SAM concept setter when supplied.
                if self._sam_concept_setter is not None:
                    self._sam_concept_setter(result.get("sam_concepts_union") or [])

                compile_turn.arm_reasoners(s, result, instruction=instruction)
                info = build_compile_info(
                    result=result,
                    instruction=instruction,
                    wall_s=time.monotonic() - t_c0,
                )
                return CompileTurnResult(info=info, raw=result)
        finally:
            with self._lock:
                s._active_compile = False

    def update_compile_delta(
        self,
        *,
        step_idx: int,
        pose_xy: tuple[float, float],
        altitude_m: float,
        heading_deg: float,
        instruction: str,
        synthesize: bool = True,
    ) -> CompileTurnResult | None:
        """Follow-on operator turn: feed ``instruction`` (a new intel
        report) into the live persistent reasoners so they update
        their beliefs and re-commit a tour, then re-arm engine state from
        the result. Falls back to a fresh compile when no reasoners are armed
        (e.g. the first turn never completed). See :meth:`update_compile`.

        ``synthesize=True`` (pre-flight / pre-sweep clarification)
        re-synthesizes the whole tour. ``synthesize=False`` (mid-flight)
        re-arms the observations only; the runner then extends the live
        tour, preserving the flown prefix.
        """
        return self.update_compile(
            step_idx=step_idx,
            pose_xy=pose_xy,
            altitude_m=altitude_m,
            heading_deg=heading_deg,
            instruction=instruction,
            delta=True,
            synthesize=synthesize,
        )

    def _compile(
        self,
        *,
        instruction: str,
        pose_xy: tuple[float, float],
        altitude_m: float,
        heading_deg: float,
        step_idx: int,
    ) -> dict:
        """Fresh compile: the compiler over this turn's input."""
        ci = self._build_compiler_input(
            instruction=instruction,
            pose_xy=pose_xy,
            altitude_m=altitude_m,
            heading_deg=heading_deg,
            step_idx=step_idx,
        )
        return self._compiler.compile(ci)

    def _compile_delta(
        self,
        *,
        instruction: str,
        pose_xy: tuple[float, float],
        altitude_m: float,
        heading_deg: float,
        step_idx: int,
        synthesize: bool = True,
    ) -> dict | None:
        """Follow-on (delta) compile: reuse the live persistent reasoners
        from the prior turn and feed them ``instruction`` as new intel.

        Returns the compile result (same shape as :meth:`_compile`), or
        ``None`` when no live reasoners are armed (the caller then falls back
        to a fresh compile). Each reused reasoner continues its prior-turn
        conversation, re-queries the now-enriched graph, and re-commits a
        tour plan; the synthesizer rebuilds the tour from the merged
        observations exactly as on a fresh turn."""
        reuse = compile_turn.delta_reuse(self.state)
        if reuse is None:
            return None
        reasoners_by_rid, plans_by_rid = reuse
        ci = self._build_compiler_input(
            instruction=instruction,
            pose_xy=pose_xy,
            altitude_m=altitude_m,
            heading_deg=heading_deg,
            step_idx=step_idx,
        )
        return self._compiler.compile(
            ci,
            reuse_reasoners=reasoners_by_rid,
            reuse_plans=plans_by_rid,
            delta_intel=instruction,
            synthesize=synthesize,
        )

    def _build_compiler_input(
        self,
        *,
        instruction: str,
        pose_xy: tuple[float, float],
        altitude_m: float,
        heading_deg: float,
        step_idx: int,
    ) -> "CompilerInput":
        """The turn's CompilerInput over this loop's runtime graph, world
        state and tile (:func:`compile_turn.compiler_input`). Shared by the
        fresh-compile and follow-on (delta) paths so both see the same live
        graph, world-state, and pose."""
        return compile_turn.compiler_input(
            self.state,
            world_state=self._world_state,
            prebake_graph=self._graph,
            base_features=self._base_features,
            tile_name=self._tile_name,
            tile_origin_xy=self._tile_origin_xy,
            ortho_ground_z_m=self._ortho_ground_z_m,
            instruction=instruction,
            pose_xy=pose_xy,
            altitude_m=altitude_m,
            heading_deg=heading_deg,
            step_idx=step_idx,
        )

    def restore_from_workdir(
        self,
        src_workdir: "Path | str",
        *,
        instruction: str,
        turn: int | None = None,
    ) -> dict:
        """Rebuild engine state from a prior run's compile, so a flight can
        resume without paying for the compile again
        (:func:`resume.restore_from_workdir`).

        The compile is the expensive half of a mission and it is already on
        disk: every turn writes ``compile/turn_<NNNN>/finalized/r*.json``
        beside ``tour.json``. This reads those records back, rebuilds the
        concept union through the SAME builder a fresh compile uses, and
        marks the instruction as already compiled so ``should_compile``
        returns False for it. ``start`` must have been called first, so the
        runtime graph and the ``sam_concept_setter`` are wired.

        ``turn`` defaults to the highest turn carrying a restorable record.
        A record is restorable when it names at least one SAM concept; a
        turn whose records name none is skipped rather than selected and
        then failing.

        The in-flight lock is deliberately NOT restored. Carrying a prior
        run's ``locked_detection_id`` / ``confirmed_target_xy`` forward
        would start every resumed flight post-commit, which is the one
        thing a resumed preflight must not do.
        """
        if self._state is None:
            raise RuntimeError("SearchLoop.start must be called before restore.")
        return resume.restore_from_workdir(
            self._state,
            self._lock,
            src_workdir,
            instruction=instruction,
            turn=turn,
            endpoint=self._compiler,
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
        altitude_m: float,
        heading_deg: float,
        instruction: str,
        detections: list,
        projected_masks: dict[int, object] | None = None,
        bounds_xy_min: tuple[float, float] | None = None,
        cell_size_m: float | None = None,
        grid_shape: tuple[int, int] | None = None,
        sensor_frames_rgb: list[np.ndarray | None] | None = None,
        view_corners_by_wedge: list[tuple | None] | None = None,
    ) -> list[dict]:
        """Fold one stop's detections into the graph and record the stop's
        perception for its grading (:func:`perception_fold.fold_stop`).

        Returns the per-step detections record (a serialisable shape).

        ``sensor_frames_rgb`` is the per-wedge RGB frame list kept, with
        ``view_corners_by_wedge`` and each detection's mask, as the stop's
        :class:`StopPerception` until the stop is finalized. Entries may be
        ``None`` for wedges whose adapter did not render an RGB frame.
        ``altitude_m``, ``heading_deg``, ``instruction`` and ``grid_shape``
        are the flight harness's call shape and are not read.
        """
        with self._lock:
            return perception_fold.fold_stop(
                self.state,
                tracker=self._world_tracker,
                shrink_on_miss=self._cfg.belief_shrink_on_miss,
                step_idx=step_idx,
                pose_xy=pose_xy,
                detections=detections,
                projected_masks=projected_masks or {},
                bounds_min=bounds_xy_min or self._tile_origin_xy,
                cell_size_m=float(cell_size_m or self._world_state.grid_domain.cell_size_m),
                sensor_frames_rgb=sensor_frames_rgb,
                view_corners_by_wedge=view_corners_by_wedge,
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
        """Shared per-stop prep: examiner + cross-pollination + verdict
        pairing + tool context.

        Called exactly ONCE per stop, in tour order, by the
        compliant-parallel dispatch. All ``_State`` mutation here,
        ``verify_arrival``'s ``ExaminerMemory`` updates + anchor-
        observation drain, and ``_run_cross_pollination_sweep``'s
        ``_State.cross_pollinate_records`` append, therefore fires
        once per stop in deterministic tour order, never racing across
        concurrent stop threads. The returned record is immutable; the
        per-reasoner rounds read it without any further shared
        per-stop work.

        ``cancel_event`` is the stop round's, the caller's to set when the
        round closes (the sweep's deadline): every Examiner call watches it,
        and once it is set the prep writes nothing to this state. ``None`` is
        a round that never closes.
        """
        cancel_event = cancel_event or threading.Event()
        # Step 1: examiner per observation (predicate verdicts). The
        # no-examiner arm (``configs/abl/no_examiner.yaml``) skips the
        # call: every observation pairs with an empty verdict, and the
        # stop's evidence is the segmented objects, the sweep and the
        # graph tools.
        verdicts = self.verify_arrival(
            stop_id=stop_id,
            observations=observations,
            operator_intel=operator_intel,
            frame_idx=frame_idx,
            step_idx=step_idx,
            cancel_event=cancel_event,
        ) if self._cfg.examiner_enabled else []

        # Step 2: cross-pollination sweep. Walk every active atomic
        # question pair across every alive reasoner against the runtime
        # graph's attribute_votes and geometry. Records flow into
        # ``_State.cross_pollinate_records`` for the next stop's decision
        # packet renderer and into the judge's atomic evidence
        # table.
        self._run_cross_pollination_sweep(
            stop_id=stop_id, frame_idx=int(frame_idx), cancel_event=cancel_event
        )

        # Step 3: pair every observation with its verdict, an empty one for
        # an observation that asked nothing, so the packet lists them all.
        observations_with_verdicts = stop_round.pair_with_verdicts(observations, verdicts)

        with self._lock:
            ctx = self._tool_ctx_for_examiner()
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

    def verify_arrival(
        self,
        *,
        stop_id: str,
        observations: list[dict],
        operator_intel: str = "",
        frame_idx: int,
        step_idx: int = 0,
        cancel_event: threading.Event,
    ) -> list[dict]:
        """Examiner fires on tour-stop arrival, one call per observation
        (:func:`examination.examine_stop`).

        Returns a list of per-observation verdict dicts, folded into the
        examiner memory and the verdict archive. Every call watches
        ``cancel_event``, the stop's round: when the round closes first,
        the calls are aborted and nothing is folded or returned.
        """
        return examination.examine_stop(
            self.state,
            self._lock,
            cfg=self._cfg,
            endpoint=self._compiler,
            world_xy=self._world_xy_for_node_locked,
            marked_views=self._build_examiner_crops_locked,
            tool_ctx=self._tool_ctx_for_examiner,
            stop_id=stop_id,
            observations=observations,
            operator_intel=operator_intel,
            frame_idx=frame_idx,
            step_idx=step_idx,
            cancel_event=cancel_event,
        )

    def _build_examiner_crops_locked(
        self,
        *,
        target_fid: str,
        questions: list[str],
        frame_idx: int,
    ) -> list[tuple[str, bytes]]:
        """The Examiner's marked views of ``target_fid`` on the frames of the
        stop ``frame_idx`` names (:func:`examiner_marks.marked_views`), or
        ``[]`` when that stop has no perception record. Caller must already
        hold ``self._lock``."""
        record = self.state.perception_by_step.get(int(frame_idx))
        if record is None or record.frames is None:
            return []
        return examiner_marks.marked_views(
            record,
            target_fid=target_fid,
            questions=questions,
            runtime_graph=getattr(self.state, "runtime_graph", None),
            prebake_graph=self._graph,
            tile_origin_xy=self._tile_origin_xy,
            cell_size_m=self._cell_size_m,
            world_xy=self._world_xy_for_node_locked,
        )

    def _run_cross_pollination_sweep(
        self,
        *,
        stop_id: str,
        frame_idx: int,
        cancel_event: threading.Event,
    ) -> int:
        """The graph's deterministic checks at this stop
        (:func:`examination.sweep_stop`): every alive Reasoner's spatial and
        class questions answered from the runtime graph, appended to
        ``_State.cross_pollinate_records`` unless the stop's round
        (``cancel_event``) closed first. Returns the number appended."""
        return examination.sweep_stop(
            self.state,
            self._lock,
            stop_id=stop_id,
            frame_idx=frame_idx,
            cancel_event=cancel_event,
            world_xy=self.world_xy_for_node,
        )

    def _tool_ctx_for_examiner(self):
        """Build a :class:`ToolContext` the examiner can run tool calls against.

        Mirrors the per-reasoner context the reasoner used at Ground: the
        runtime graph (a shared mutable reference) and the tile metadata
        for spatial filters. ``grid_shape`` is unused by the tool surface
        the examiner touches (``search_features`` /
        ``get_feature_context`` read graph-only), so (0, 0) stands in.
        """
        from worlds.search.llm.tools import ToolContext

        s = self.state
        cell_size_m = self._cell_size_m
        return ToolContext(
            scene=[],
            grid_shape=(0, 0),
            features=self._base_features or {},
            graph=s.runtime_graph,
            tile_name=self._tile_name,
            tile_origin_xy=self._tile_origin_xy,
            cell_size_m=cell_size_m,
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
        """One persistent-reasoner round for ``rid`` against the
        immutable ``prep_record`` from :meth:`advance_at_stop_prep`
        (:func:`stop_round.reasoner_round`).

        Returns ``(reply, packet)``; ``(None, None)`` means the round
        was skipped (idempotency guard already saw this stop for this
        rid, or the reasoner has no reasoner) or its stop round closed
        before it finished. The per-reasoner lock serialises rounds
        against the SAME rid; distinct rids carry independent
        ``Reasoner`` transcripts and run concurrently.

        ``cancel_event`` is the stop round's, the caller's to set when the
        round closes (the sweep's deadline), and every call of this round
        watches it. When it is set first, the round is undone: its stop
        and transcript turns are taken back. ``None`` is a round that never
        closes.
        """
        return stop_round.reasoner_round(
            self.state,
            self._lock,
            rid=rid,
            prep=prep_record,
            cancel_event=cancel_event or threading.Event(),
            reasoner_lock=lambda: self._get_per_reasoner_lock(rid),
            cfg=self._cfg,
            legal_targets=self._legal_target_fids_locked,
            world_xy=self._world_xy_for_node_locked,
        )

    def _get_per_reasoner_lock(self, rid: int) -> threading.Lock:
        """Lazily create + return the non-reentrant ``threading.Lock``
        guarding rid's ``Reasoner`` transcript. Two concurrent
        stop-round threads for the same rid serialise through this
        lock; different rids proceed in parallel. The meta-lock guards
        the dict mutation only and is released before the returned
        lock is acquired."""
        key = int(rid)
        with self._stop_round_locks_meta:
            lock = self._stop_round_per_reasoner_locks.get(key)
            if lock is None:
                lock = threading.Lock()
                self._stop_round_per_reasoner_locks[key] = lock
        return lock

    def advance_at_stop_finalize(
        self,
        *,
        prep_record: "StopPrep",
        alive_h: list[int],
        replies_by_rid: dict[int, Any],
        packets_by_rid: dict[int, str],
        workdir: Path | str | None = None,
    ) -> None:
        """Fold the per-rid replies into ``_State``, release the stop's
        perception, and persist the per-stop artefacts
        (:func:`stop_round.finalize_stop`). Called exactly ONCE per stop, in
        tour order, after every per-rid reasoner round for the stop has
        finished. ``stop_round_seq`` therefore advances once per stop in
        deterministic tour order, matching the serial path.
        """
        stop_round.finalize_stop(
            self.state,
            self._lock,
            prep=prep_record,
            alive_h=alive_h,
            replies_by_rid=replies_by_rid,
            packets_by_rid=packets_by_rid,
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
        workdir: Path | str | None = None,
    ) -> dict[str, Any] | None:
        """Cross-reasoner end-of-tour judge.

        Runs one LLM call that sees every alive reasoner's last
        ``record_evidence`` payload, the cross-pollination records and
        runtime examiner verdicts, and the runtime ObjectGraph's
        neighbours block. Returns one of:

          * ``{"terminal": "submit_final_target", "target_fid": str,
              "rationale": str, ...}``; the engine has set
              ``confirmed_target_xy`` + ``locked_detection_id`` by the
              time this returns; the replay's commit leg flies to it.
          * ``{"terminal": "request_second_pass",
              "viewpoints_to_revisit": [...], "reason": str, ...}``;
              the runner is expected to project the requested viewpoints
              via :func:`worlds.search.feature_tour.apply_judge_extension` and append
              them to the tour. The list keeps only the objects the graph
              places; a request that places none is never returned, the
              forced pass answers it at once. The engine bumps
              ``_State.judge_extension_count`` so the next call
              counts down toward the forced-commit pass.
          * ``{"terminal": "already_committed"}`` when
              ``confirmed_target_xy`` is already set (idempotent
              re-entry).

        Up to ``cfg.judge_max_extensions`` (default 2)
        ``request_second_pass`` returns are tolerated; the next call
        switches the tool surface to ``submit_final_target`` only and
        the model must commit.

        Below the Judge sits the fallback ladder
        (:mod:`worlds.search.adjudication`), whose floor always grounds a
        pre-flight potential target: it falls back through the agents'
        binding candidates to the lowest-rid reasoner's first grounded
        question-tree leaf referent, and grounding is prebake-aware. So
        ``None`` returns only in a catastrophic state where no alive
        reasoner carries any groundable target at all.

        Safe to call multiple times; once ``confirmed_target_xy`` is
        set the call returns immediately with ``"already_committed"``.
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
