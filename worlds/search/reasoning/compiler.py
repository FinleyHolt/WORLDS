"""The pre-flight compile: L Reasoners to one sensing tour (§III-C, Algorithm 1 lines 1–5).

:meth:`WorldsCompiler.compile` runs one compile turn as five stages, one
method each, in the order Algorithm 1 states them:

  1. Interpret race (:meth:`~WorldsCompiler._phase_interpret`, lines 1–2):
     launch L Reasoners in parallel, differing only in sampling seed, each
     committing an Interpret plan (``interpret.py``) under
     ``interpret_deadline_s``. A follow-on turn re-arms the live Reasoners of
     the last compile instead.
  2. Concept union (:meth:`~WorldsCompiler._phase_concept_union`, line 4):
     the plans' segmentation concepts, unioned and frozen for the episode
     (``concept_union.py``). No segmentation runs before takeoff.
  3. Ground/Ask race with keep-first-M
     (:meth:`~WorldsCompiler._phase_ground_and_ask`, lines 2–4): each
     Reasoner grounds its reading with Find/Inspect and commits a tour plan
     (``reasoner_loop.run_ground_and_ask``); the first M valid plans are
     kept and the rest cancelled on the wire (``race.py``).
  4. Broken-plan filter (:meth:`~WorldsCompiler._phase_broken_filter`,
     line 4): a plan whose observations reach no grounded question is
     broken (``tour_synth.is_reasoner_plan_broken``); with none alive the
     runtime aborts before flight.
  5. Tour synthesis (:meth:`~WorldsCompiler._phase_tour_synthesis`, line 5):
     the alive plans' observations, covered by the fewest views and
     ordered as an open path (``tour_synth.synthesize_tour``), written to
     ``tour.json``.

There is no LLM critic; deterministic validators police every structured
commit. When the constructor is given a ``workdir`` (or
``SEARCH_COMPILE_WORKDIR`` is set), each Reasoner's finalized record is
written as soon as it finishes and the tour when it is built
(:class:`CompileWorkdir`). A compile the infrastructure failed raises
:class:`CompileInfraError`: one no Reasoner survives after the transport
lost any of them is an outage, never a scored "no plans". One with no
instruction, or whose every Reasoner failed on its own output, returns an
empty result whose ``error_kind`` says why; one that keeps a Reasoner names
the Reasoners the serve cost it (``ensemble.lost_to_transport_rids``).
"""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from worlds.llm.http import CallCancelled
from worlds.search.llm.tools import ToolContext
from worlds.search.protocol import CompilerInput, EvidenceItem
from worlds.search.reasoning.concept_union import (
    ConceptUnionBuilder,
    ConceptUnionResult,
    extract_reasoner_concepts,
)
from worlds.search.reasoning.errors import (
    CompileInfraError,
    drops_a_reasoner,
    is_cuda_oom,
    is_transient_infra,
    summarise_exc,
)
from worlds.search.reasoning.interpret import build_tile_summary, render_evidence_brief
from worlds.search.reasoning.race import wait_all_under_deadline, wait_first_m_under_deadline
from worlds.search.reasoning.reasoner_loop import (
    InterpretOutput,
    run_ground_and_ask,
    run_interpret,
)
from worlds.search.reasoning.receipt_to_plan import plans_from_tour_plans
from worlds.search.reasoning.tour_synth import (
    TourSynthesizerConfig,
    is_reasoner_plan_broken,
    reasoner_plan_to_dict,
    synthesize_tour,
)
from worlds.search.reasoning.workdir import CompileWorkdir

log = logging.getLogger(__name__)


_DEFAULT_VLLM_BASE_URL = "http://127.0.0.1:8001/v1"
_DEFAULT_LLM_MODEL = os.environ.get("LLM_MODEL", "inkling-small")


# ---------------------------------------------------------------------------
# The records a compile hands on
# ---------------------------------------------------------------------------


def _interpret_to_parse_tree_stub(interpret_plan: dict) -> dict:
    """Adapt an Interpret plan into a parse_tree-shaped dict.

    Downstream consumers (CityNav runner's TargetSpec build, the
    benchmark adapter) read parse_tree.target_noun / sam_concepts. The
    stub keeps that surface alive without dragging in the deleted
    parser schema.
    """
    target = interpret_plan.get("target_noun") or ""
    return {
        "target_noun": target,
        "target_habitat": interpret_plan.get("target_habitat") or "",
        "target_clause_id": "target",
        "clauses": [
            {
                "id": "target",
                "raw": target,
                "role": "target",
                "anchor": target,
                "anchor_kind": "common",
                "spatial_intent": interpret_plan.get("rough_plan") or "",
                "budget_hint": 0,
                "sam_concept": "",
            }
        ],
        "sam_concepts": list(interpret_plan.get("sam_concepts") or []),
    }


def _interpret_row(
    rid: int, seed: int | None, plan: dict | None, *, error: str | None, parse_ms: float
) -> dict:
    """One Reasoner's row out of Interpret: its parse tree (``None`` when
    Interpret failed, with ``error`` saying why)."""
    return {
        "reasoner_id": rid,
        "seed": seed,
        "parse_tree": _interpret_to_parse_tree_stub(plan) if plan is not None else None,
        "error": error,
        "parse_ms": parse_ms,
    }


def _finalize_reasoner(
    reasoner_id: int,
    interpret_plan: dict,
    transcript: list[dict],
    *,
    t_start: float,
    parse_ms: float,
    seed: int | None,
) -> dict:
    """Assemble the per-reasoner finalized dict consumed by the
    broken filter, tour synth, and runtime."""
    parse_tree_view = _interpret_to_parse_tree_stub(interpret_plan)
    return {
        "reasoner_id": reasoner_id,
        "seed": seed,
        "parse_tree": parse_tree_view,
        "program": {"layers": []},
        "receipt": {
            "target_noun": interpret_plan.get("target_noun") or "",
            "target_habitat": interpret_plan.get("target_habitat") or "",
            "clauses": [],
            "unresolved_clauses": [],
        },
        "summary": interpret_plan.get("rough_plan") or "",
        "unresolved_clauses": [],
        "transcript": transcript,
        "error": None,
        "timing_ms": {
            "parse": parse_ms,
            "total": round((time.monotonic() - t_start) * 1000, 1),
        },
        "elapsed_s": round(time.monotonic() - t_start, 3),
    }


def _unfinished_record(
    h: dict, *, rid: Any, summary: str, error: str | None, ms: float, **extra: Any
) -> dict:
    """The record of a Reasoner whose Ground and Ask produced no plan: it
    raised, was culled, or had no Interpret to continue. It carries no
    observations, so the broken filter drops it."""
    return {
        "reasoner_id": rid,
        "seed": h.get("seed"),
        "program": None,
        "receipt": None,
        "summary": summary,
        "error": error,
        **extra,
        "_ground_and_ask_ms": ms,
    }


def _cancelled_record(h: dict, *, reason: str) -> dict:
    """Finalized record for a reasoner the race cancelled.

    Mirrors the record of a reasoner a stage dropped (``ReasonerDropped``):
    ``dropped=True``, no ``tour_plan_observations``. The broken filter drops
    these records because they reach no question-tree leaves.
    """
    rid = int(h["reasoner_id"])
    return {
        "reasoner_id": rid,
        "seed": h.get("seed"),
        "dropped": True,
        "dropped_reason": reason,
        "error": f"dropped: {reason}",
        "program": None,
        "receipt": None,
        "summary": "",
        "transcript": [],
        "tour_plan_receipt": None,
        "_ground_and_ask_ms": 0.0,
    }


def _finalized_from_ground_and_ask(
    h: dict, interpreted: InterpretOutput, out: dict, *, t_start: float, ms: float
) -> dict:
    """The finalized record of a Reasoner whose Ground and Ask returned:
    its tour plan (receipt, observations, question forest), or the drop."""
    rid = h["reasoner_id"]
    finalized = _finalize_reasoner(
        rid,
        interpreted.plan,
        out["transcript"],
        t_start=t_start,
        parse_ms=h["parse_ms"],
        seed=h.get("seed"),
    )
    finalized["_ground_and_ask_ms"] = ms
    finalized["tour_plan_receipt"] = out.get("tour_plan_receipt")
    # ``submit_tour_plan`` carries the per-reasoner observation
    # flat list. The tour synthesizer reads these via
    # ``plans_from_tour_plans``; the broken filter drops any
    # reasoner whose observations reach no grounded leaf.
    tour_observations = out.get("tour_plan_observations")
    if isinstance(tour_observations, list):
        finalized["tour_plan_observations"] = tour_observations
    # Per-reasoner Question forest from the tour plan (leaves
    # + compositions; ids prefixed with the reasoner tag). The
    # Examiner grades its leaves at the stops, and the Reasoner
    # reads it back in every stop packet.
    tour_questions = out.get("questions")
    if isinstance(tour_questions, list):
        finalized["questions"] = list(tour_questions)
    # Stash the live Reasoner so the engine can drive per-stop
    # rounds against the same conversation post-compile. The
    # underscore prefix tells the workdir writer to drop it
    # from ``finalized/r*.json``; the reasoner is a live object,
    # not JSON-serialisable. The engine reads this in
    # ``SearchLoop.update_compile`` after ``compile()`` returns.
    persistent_reasoner = out.get("reasoner")
    if persistent_reasoner is not None:
        finalized["_persistent_reasoner"] = persistent_reasoner
        # Stash the Interpret plan beside the live reasoner so a
        # follow-on (delta) turn can reconstruct an InterpretOutput
        # wrapping the same reasoner without re-running Interpret.
        # Underscore-prefixed so the workdir writer drops it.
        finalized["_interpret_plan"] = dict(interpreted.plan or {})
    if out.get("dropped"):
        finalized["dropped"] = True
        finalized["dropped_reason"] = out.get("dropped_reason")
        if not finalized.get("error"):
            finalized["error"] = f"dropped: {out.get('dropped_reason')}"
    return finalized


def _persist(workdir: CompileWorkdir | None, finalized: dict) -> None:
    """Write a Reasoner's finalized record as soon as its worker finishes,
    so the tour build can pick up its observations before the broken
    filter runs. A failed write raises: a full or stale disk is the host's
    (``errors.is_host_fault``, the episode re-queued) and anything else a
    defect, never a record silently missing from the attempt."""
    if workdir is None or not workdir.is_active:
        return
    workdir.write_one_finalized(finalized)


def _is_alive_finalized(result: dict) -> bool:
    """The keep-first-M race's validity test: a record whose tour plan
    reaches a grounded question (the broken filter's rule), so the M kept
    are M usable plans, not just M structurally valid records."""
    if not result or result.get("dropped") or result.get("error"):
        return False
    # A record that reached here passed Ask's validators; a raise reading its
    # plan is a defect, and it leaves the race (``race._abandon``).
    plans = plans_from_tour_plans(finalized=[result])
    if not plans:
        return False
    return not is_reasoner_plan_broken(plans[0])


# ---------------------------------------------------------------------------
# A compile's inputs and its empty results
# ---------------------------------------------------------------------------


def _build_instruction(mission: dict | None) -> str:
    if mission is None:
        return ""
    return str(mission.get("instruction") or mission.get("goal") or "").strip()


def _resolve_vllm(model: str | None) -> tuple[str, str, str]:
    """Resolve (model, base_url, api_key) from env defaults if not supplied."""
    base_url = os.environ.get("LLM_BASE_URL", _DEFAULT_VLLM_BASE_URL)
    api_key = os.environ.get("LLM_API_KEY", "EMPTY")
    resolved_model = model or _DEFAULT_LLM_MODEL
    return resolved_model, base_url, api_key


def _raise_if_the_serve_cost_the_compile(
    lost: dict[int, BaseException], n_launched: int, stage: str
) -> None:
    """Called when no Reasoner survived ``stage``: raise
    ``CompileInfraError(serve_unreachable)`` when the transport lost any of
    them (after its own retries). The survivors the serve took are the
    outage's, so the compile never got a fair run, whatever the others
    failed on. With none lost, every Reasoner failed on its own output (or
    was culled), and the empty compile stays a scored outcome."""
    if not lost:
        return
    first = lost[min(lost)]
    raise CompileInfraError(
        f"no Reasoner survived {stage}; {len(lost)} of {n_launched} lost the serve: "
        f"{type(first).__name__}: {first}",
        cause_tag="serve_unreachable",
    ) from first


def _empty_result(
    error: str,
    *,
    error_kind: str | None = None,
    reason: str | None = None,
) -> dict:
    """Return a minimal result dict when no reasoner produced a tour.

    ``error_kind`` is a stable machine-readable tag (e.g.
    ``"no_instruction"``, ``"no_resolvable_observation"``) downstream
    consumers (the episode row, the runtime gate) can branch on
    without parsing ``error``'s free text. ``reason`` is an optional
    short structured tail (e.g. ``"5/5 reasoners broken"``) that
    augments the warn log.
    """
    if reason:
        log.warning(
            "compile aborted [%s]: %s (%s)", error_kind or "unspecified", error, reason
        )
    else:
        log.warning("compile aborted [%s]: %s", error_kind or "unspecified", error)
    return {
        "reasoners": [],
        "ensemble": {
            "launch_l": 0,
            "alive_rids": [],
            "broken_rids": [],
        },
        "alive_rids": [],
        "broken_rids": [],
        "program": None,
        "receipt": None,
        "resolver_evidence": [],
        "unresolved_anchors": [],
        "warnings": [error],
        "error": error,
        "error_kind": error_kind,
        "reason": reason,
    }


@dataclass
class _Turn:
    """One compile turn's inputs, read once off the ``CompilerInput``, and
    the per-stage timings it accumulates (``result["timing_detail"]``)."""

    inp: CompilerInput
    instruction: str
    scene: list
    grid_shape: tuple[int, int]
    tile_origin_xy: tuple[float, float]
    cell_size_m: float
    #: L, the Reasoners a fresh turn launches.
    n: int
    seed_base: int
    workdir: CompileWorkdir
    tool_result_cache: dict | None
    tool_cache_counters: dict | None
    timing_detail: dict[str, dict] = field(default_factory=dict)
    #: The Reasoners the transport lost, by id, at Interpret or at Ground
    #: and Ask: the fault that took each.
    lost: dict[int, BaseException] = field(default_factory=dict)


@dataclass
class _Interpreted:
    """What the Interpret stage hands on: the live Reasoners by id, one row
    per Reasoner (its parse tree, or the error), the plans by id, the
    Reasoners whose call failed on the transport, and the stage's start
    (each finalized record's clock runs from it) and wall time."""

    outputs: dict[int, InterpretOutput]
    reasoners: list[dict]
    plans: dict[int, dict]
    faults: dict[int, BaseException]
    t0: float
    wall_ms: float

    @property
    def parseable(self) -> list[dict]:
        """The rows of the Reasoners whose Interpret produced a plan."""
        return [h for h in self.reasoners if h.get("parse_tree")]


def _tile_bounds(turn: _Turn) -> tuple[float, float, float, float]:
    """The tile's ``(x0, y0, x1, y1)`` in world metres."""
    grid_h, grid_w = (
        (int(turn.grid_shape[0]), int(turn.grid_shape[1])) if turn.grid_shape else (0, 0)
    )
    tile_x0, tile_y0 = (
        (float(turn.tile_origin_xy[0]), float(turn.tile_origin_xy[1]))
        if turn.tile_origin_xy
        else (0.0, 0.0)
    )
    return (
        tile_x0,
        tile_y0,
        tile_x0 + grid_w * float(turn.cell_size_m),
        tile_y0 + grid_h * float(turn.cell_size_m),
    )


def _tour_altitude_m(inp: CompilerInput) -> float:
    """The tour's altitude: the sensor config's ``altitude_m`` (the
    input's own, else its world state's), else the input's
    ``start_altitude_m`` (the runner's, via ``SearchLoop.update_compile``),
    else 50 m. A value that is not a number is skipped."""
    tour_altitude_m = 50.0
    start_alt = getattr(inp, "start_altitude_m", None)
    if start_alt is not None:
        try:
            tour_altitude_m = float(start_alt)
        except (TypeError, ValueError):
            pass
    sensor = getattr(inp, "sensor_config", None)
    if sensor is None:
        ws = getattr(inp, "world_state", None)
        sensor = getattr(ws, "sensor_config", None) if ws is not None else None
    if isinstance(sensor, dict) and "altitude_m" in sensor:
        try:
            tour_altitude_m = float(sensor["altitude_m"])
        except (TypeError, ValueError):
            pass
    return tour_altitude_m


def _tour_start_xy(
    inp: CompilerInput, tile_bounds: tuple[float, float, float, float]
) -> tuple[float, float]:
    """Where the tour starts: the robot's pose, else the tile's centre."""
    start_xy: tuple[float, float] = (
        float(tile_bounds[0] + 0.5 * (tile_bounds[2] - tile_bounds[0])),
        float(tile_bounds[1] + 0.5 * (tile_bounds[3] - tile_bounds[1])),
    )
    robot_pose = getattr(inp, "robot_pose", None)
    if robot_pose is not None:
        try:
            start_xy = (float(robot_pose.x), float(robot_pose.y))
        except AttributeError:
            pass
    return start_xy


def _best_record(finalized: list[dict], alive_rids: list[int]) -> dict | None:
    """The best Reasoner's record: the lowest alive reasoner_id (a
    deterministic tie-break), else the first record (no plan is alive, and
    the runtime's pre-flight gate aborts before takeoff), else ``None``."""
    if alive_rids:
        best_rid_int = min(alive_rids)
        return next(h for h in finalized if int(h["reasoner_id"]) == best_rid_int)
    if finalized:
        return finalized[0]
    return None


# ---------------------------------------------------------------------------
# Compiler
# ---------------------------------------------------------------------------


class WorldsCompiler:
    """The pre-flight compile: L Reasoners, their concept union, the first M
    valid tour plans, the broken filter, and the tour synthesized from the
    alive plans.

    ``launch_l`` (the paper's L, default 5) is the test-time-compute knob;
    ``keep_m`` (M) is how many plans the Ground-and-Ask race keeps.
    """

    def __init__(
        self,
        model: str | None = None,
        vllm_url: str | None = None,
        api_key: str | None = None,
        workdir: Path | None = None,
        launch_l: int | None = None,
        interpret_deadline_s: float | None = None,
        ground_and_ask_deadline_s: float | None = None,
        keep_m: int | None = None,
        sensor_description: str = "",
    ) -> None:
        self.model, resolved_url, resolved_key = _resolve_vllm(model)
        self.vllm_url = vllm_url or resolved_url
        # api_key defaults to None (not the "EMPTY" sentinel) so an unset arg
        # falls back to the LLM_API_KEY resolved from the environment instead of
        # masking it with a truthy placeholder.
        self.api_key = api_key or resolved_key
        # Each stage launches ``launch_l`` reasoner workers (the paper's L)
        # and waits for every one to finish or for the hard ``deadline_s``
        # ceiling to fire. Stragglers past the deadline get their HTTP
        # stream torn down by the cancel-event watchdog.
        env_launch = os.environ.get("SEARCH_LAUNCH_L")
        env_interpret_deadline = os.environ.get("SEARCH_INTERPRET_DEADLINE_S")
        env_ground_and_ask_deadline = os.environ.get("SEARCH_GROUND_AND_ASK_DEADLINE_S")
        env_keep_m = os.environ.get("SEARCH_KEEP_M")
        self.launch_l = int(
            launch_l
            if launch_l is not None
            else (env_launch if env_launch is not None else 5)
        )
        if self.launch_l < 1:
            self.launch_l = 1
        self.interpret_deadline_s = float(
            interpret_deadline_s
            if interpret_deadline_s is not None
            else (env_interpret_deadline if env_interpret_deadline is not None else 120.0)
        )
        self.ground_and_ask_deadline_s = float(
            ground_and_ask_deadline_s
            if ground_and_ask_deadline_s is not None
            else (env_ground_and_ask_deadline if env_ground_and_ask_deadline is not None else 900.0)
        )
        # The keep-first-M cull at the tour-plan commitment boundary, the
        # paper's M (short-m@k, arXiv 2505.17813: of k samples run in
        # parallel, keep the first m to finish). When set, ``_race_ground_and_ask`` returns as soon as
        # ``keep_m`` reasoners commit a non-broken tour plan; the remaining
        # slots get their HTTP stream torn down. ``None`` keeps the baseline
        # wait-all behaviour. Empty / non-integer env values fall through to
        # ``None``.
        keep_m_raw = keep_m if keep_m is not None else env_keep_m
        self.keep_m: int | None
        if keep_m_raw is None or (
            isinstance(keep_m_raw, str) and not keep_m_raw.strip()
        ):
            self.keep_m = None
        else:
            try:
                self.keep_m = int(keep_m_raw)
            except (TypeError, ValueError):
                self.keep_m = None
        self.sensor_description = sensor_description or ""
        if workdir is None:
            env_workdir = os.environ.get("SEARCH_COMPILE_WORKDIR", "").strip()
            workdir = Path(env_workdir) if env_workdir else None
        self.workdir: Path | None = workdir
        self._last_ground_and_ask_race: dict | None = None
        self._last_interpret_race: dict | None = None
        # Short-m@k summary, populated only when ``keep_m`` is set.
        # Shape mirrors ``ground_and_ask_race`` plus a ``keep_m`` field;
        # lands in the returned ``timing_detail`` under ``keep_m_race``.
        self._last_keep_m_race: dict | None = None

    # ------------------------------------------------------------------
    # Public entrypoint
    # ------------------------------------------------------------------

    def compile(
        self,
        inp: CompilerInput,
        *,
        reuse_reasoners: dict[int, Any] | None = None,
        reuse_plans: dict[int, dict] | None = None,
        delta_intel: str | None = None,
        synthesize: bool = True,
    ) -> dict:
        """Run one compile turn.

        ``reuse_reasoners`` + ``delta_intel`` drive a follow-on (delta) turn:
        instead of spawning fresh Interpret reasoners, the live persistent
        reasoners are wrapped as ``InterpretOutput`` (Interpret LLM skipped) and
        ``delta_intel`` is fed into each reasoner's Ground-and-Ask continuation so it
        updates its belief and re-commits a tour plan. The cheap concept
        union, ctx build, broken filter, and tour synthesis all run
        unchanged. Single-turn calls leave all three None.

        ``synthesize=False`` returns after the broken filter without
        re-synthesizing a whole tour or writing ``tour.json``: the result
        still carries the re-armed reasoners, ensemble, and per-reasoner
        observations. Used by a mid-flight follow-on, where the runner
        extends the live tour from the updated observations (preserving the
        flown prefix) rather than replacing it.
        """
        scene = list(inp.scene or [])
        grid_shape: tuple[int, int] = (int(inp.grid_shape[0]), int(inp.grid_shape[1]))
        instruction = _build_instruction(inp.mission)
        if not instruction:
            return _empty_result("no instruction in mission", error_kind="no_instruction")

        t0 = time.monotonic()
        compile_started_at = time.time()
        turn = self._open_turn(inp, instruction=instruction, scene=scene, grid_shape=grid_shape)

        # Algorithm 1 lines 1–2: Interpret, L Reasoners in parallel.
        interpreted = self._phase_interpret(
            turn, reuse_reasoners=reuse_reasoners, reuse_plans=reuse_plans
        )
        turn.lost.update(interpreted.faults)
        parseable = interpreted.parseable
        if not parseable:
            _raise_if_the_serve_cost_the_compile(turn.lost, turn.n, "Interpret")
            errs = [h.get("error") for h in interpreted.reasoners if h.get("error")]
            return _empty_result(
                f"all {turn.n} Interpret calls failed: {errs[:3]}",
                error_kind="interpret_all_failed",
                reason=f"{turn.n}/{turn.n} Interpret workers errored",
            )

        # Line 4: the concept union, frozen for the episode; one tool
        # context per Reasoner over the one shared world-state graph.
        sam_phase_t0 = time.monotonic()
        union_stats: dict[str, float] = {}
        union_result = self._phase_concept_union(parseable=parseable, stats_out=union_stats)
        turn.timing_detail["concept_union"] = {
            "wall_ms": round(float(union_stats.get("concept_union_ms", 0.0)), 1),
        }
        ctxs_by_rid = {h["reasoner_id"]: self._tool_context(turn) for h in parseable}
        sam_phase_ms = (time.monotonic() - sam_phase_t0) * 1000
        log.info(
            "SAM phase: %d reasoners prepped in %.0fms",
            len(parseable),
            sam_phase_ms,
        )

        # Lines 2–4: Ground and Ask, the first M valid plans kept.
        finalized, resolve_phase_ms = self._phase_ground_and_ask(
            turn,
            interpreted,
            ctxs_by_rid=ctxs_by_rid,
            sam_concept_union=list(union_result.union),
            delta_intel=delta_intel,
        )

        # Line 4: the broken-plan filter.
        filter_t0 = time.monotonic()
        alive_rids, broken_rids = self._phase_broken_filter(finalized=finalized, n=turn.n)
        filter_ms = (time.monotonic() - filter_t0) * 1000
        turn.timing_detail["broken_filter"] = {"wall_ms": round(filter_ms, 1)}
        if not alive_rids:
            _raise_if_the_serve_cost_the_compile(turn.lost, turn.n, "Ground and Ask")
        if turn.lost:
            log.warning(
                "compile: %d of %d Reasoners lost to the transport (%s); %d alive",
                len(turn.lost), turn.n, sorted(turn.lost), len(alive_rids),
            )

        best = _best_record(finalized, alive_rids)
        if best is None:
            errs = [h.get("error") for h in finalized if h.get("error")]
            return _empty_result(
                f"all {turn.n} reasoners broken (no grounded tour-plan observations): {errs[:3]}",
                error_kind="all_reasoners_broken",
                reason=f"{turn.n}/{turn.n} reasoners broken at Ground and Ask",
            )

        if turn.tool_cache_counters is not None:
            hits = int(turn.tool_cache_counters.get("hits", 0))
            misses = int(turn.tool_cache_counters.get("misses", 0))
            log.info("tool cache: %d hits / %d misses", hits, misses)
            turn.timing_detail["compile_cache"] = {
                "tool_hits": hits,
                "tool_misses": misses,
            }
        elapsed = time.monotonic() - t0
        result = self._result(
            turn,
            finalized=finalized,
            alive_rids=alive_rids,
            broken_rids=broken_rids,
            best=best,
            union_result=union_result,
            timing_ms={
                "parse_phase": round(interpreted.wall_ms, 1),
                "sam_phase": round(sam_phase_ms, 1),
                "resolve_phase": round(resolve_phase_ms, 1),
                "broken_filter": round(filter_ms, 1),
                "total": round(elapsed * 1000, 1),
            },
            compile_started_at=compile_started_at,
        )

        if not synthesize:
            # Mid-flight follow-on (delta) turn: the reasoners have re-armed
            # their observations; skip the whole-tour re-synthesis and the
            # tour.json write so the in-flight tour is not replaced. The
            # runner extends the live FeatureTour from these observations.
            log.info(
                "compile: synthesize=False (follow-on); returning %d "
                "alive reasoners without re-synthesizing the tour",
                len(alive_rids),
            )
            return result

        # Line 5: the shared tour.
        self._phase_tour_synthesis(
            turn,
            result,
            finalized=finalized,
            alive_rids=alive_rids,
            interpret_plans=interpreted.plans,
        )
        return result

    def _result(
        self,
        turn: _Turn,
        *,
        finalized: list[dict],
        alive_rids: list[int],
        broken_rids: list[int],
        best: dict,
        union_result: ConceptUnionResult,
        timing_ms: dict[str, float],
        compile_started_at: float,
    ) -> dict:
        """The compile's result: every Reasoner's finalized record, the
        ensemble's alive and broken ids, the best Reasoner's program and
        receipt, the concept union, and the timings."""
        resolver_evidence: list[EvidenceItem] = []
        return {
            "reasoners": finalized,
            "ensemble": {
                "launch_l": turn.n,
                "alive_rids": list(alive_rids),
                "broken_rids": list(broken_rids),
                "best_reasoner_id": best["reasoner_id"],
                # The Reasoners the transport lost; the row counts them.
                "lost_to_transport_rids": sorted(turn.lost),
            },
            "alive_rids": list(alive_rids),
            "broken_rids": list(broken_rids),
            "best_reasoner_id": best["reasoner_id"],
            "instruction": turn.instruction,
            "mission": turn.inp.mission,
            "model": self.model,
            "program": best.get("program"),
            "receipt": best.get("receipt"),
            "resolver_evidence": resolver_evidence,
            "sam_concepts_union": list(union_result.union),
            "sam_concepts_union_specs": [
                {"class": s.get("class"), "roles": list(s.get("roles") or [])}
                for s in (union_result.union_specs or [])
            ],
            "unresolved_anchors": [],
            "warnings": [],
            "timing_ms": timing_ms,
            "timing_detail": dict(turn.timing_detail),
            "compile_started_at": compile_started_at,
            "compile_finished_at": time.time(),
        }

    def _open_turn(
        self,
        inp: CompilerInput,
        *,
        instruction: str,
        scene: list,
        grid_shape: tuple[int, int],
    ) -> _Turn:
        """Read the turn's inputs and reset what the last turn left: the race
        summaries, the seed base, the tool-result memo."""
        # The Find/Inspect memo lives for this one pass: a pass reads one
        # graph state from one pose, and nothing the memo holds reaches a
        # later compile or a later episode this worker flies.
        # ``SEARCH_COMPILE_CACHE=0`` disables it for A/B latency measurement.
        # The counters dict is shared with every ``ToolContext`` built below
        # so ``dispatch_tool`` increments land here.
        cache_enabled = os.environ.get("SEARCH_COMPILE_CACHE", "1") != "0"
        self._last_ground_and_ask_race = None
        self._last_interpret_race = None
        self._last_keep_m_race = None
        env_seed_base = os.environ.get("SEARCH_SEED_BASE")
        if env_seed_base is not None:
            seed_base = int(env_seed_base) & 0xFFFFFFFF
        else:
            seed_base = time.time_ns() & 0xFFFFFFFF
        turn = _Turn(
            inp=inp,
            instruction=instruction,
            scene=scene,
            grid_shape=grid_shape,
            tile_origin_xy=inp.tile_origin_xy or (0.0, 0.0),
            cell_size_m=inp.cell_size_m if inp.cell_size_m is not None else 5.0,
            # ``n`` is the launch count L (fresh-context reasoners spawned
            # for Interpret). Interpret, then Ground and Ask, each run their
            # own race over those workers, with their own deadline.
            n=max(1, int(self.launch_l)),
            seed_base=seed_base,
            workdir=CompileWorkdir(self.workdir, int(inp.step_idx)),
            tool_result_cache={} if cache_enabled else None,
            tool_cache_counters={"hits": 0, "misses": 0} if cache_enabled else None,
        )
        log.info(
            "Generating %d reasoners on instruction %r (model=%s); "
            "interpret deadline=%.0fs, ground-and-ask deadline=%.0fs",
            turn.n,
            instruction[:80],
            self.model,
            float(self.interpret_deadline_s),
            float(self.ground_and_ask_deadline_s),
        )
        return turn

    def _tool_context(self, turn: _Turn) -> ToolContext:
        """One Reasoner's tool context over the one shared world-state graph,
        sharing the turn's tool-result memo and its counters."""
        inp = turn.inp
        return ToolContext(
            scene=turn.scene,
            grid_shape=turn.grid_shape,
            features=inp.features or {},
            tile_name=inp.tile_name,
            graph=inp.graph,
            robot_pose=inp.robot_pose,
            tile_origin_xy=turn.tile_origin_xy,
            cell_size_m=turn.cell_size_m,
            tool_result_cache=turn.tool_result_cache,
            tool_cache_counters=turn.tool_cache_counters,
        )

    # ------------------------------------------------------------------
    # Stage 1: Interpret (Algorithm 1 lines 1–2)
    # ------------------------------------------------------------------

    def _phase_interpret(
        self,
        turn: _Turn,
        *,
        reuse_reasoners: dict[int, Any] | None,
        reuse_plans: dict[int, dict] | None,
    ) -> _Interpreted:
        """Launch L Reasoners through Interpret, or, on a follow-on turn,
        re-arm the live ones without an Interpret call."""
        evidence_log = list(turn.inp.evidence_log or [])
        evidence_brief = render_evidence_brief(evidence_log)
        if evidence_log:
            log.info(
                "Multi-turn context: %d prior evidence items folded into intel packet",
                len(evidence_log),
            )

        parse_phase_t0 = time.monotonic()
        faults: dict[int, BaseException] = {}
        if reuse_reasoners:
            outputs, reasoners, plans = self._reuse_reasoners(
                turn, reuse_reasoners=reuse_reasoners, reuse_plans=reuse_plans
            )
        else:
            tile_summary = build_tile_summary(
                scene=turn.scene,
                grid_shape=turn.grid_shape,
                inp_features=turn.inp.features or {},
                tile_name=turn.inp.tile_name,
                graph=turn.inp.graph,
                cell_size_m=turn.cell_size_m,
            )
            outputs, reasoners, faults = self._run_interpret_parallel(
                instruction=turn.instruction,
                tile_summary=tile_summary,
                evidence_brief=evidence_brief,
                n=turn.n,
                seed_base=turn.seed_base,
            )
            plans = {rid: s.plan for rid, s in outputs.items()}
        interpreted = _Interpreted(
            outputs=outputs,
            reasoners=reasoners,
            plans=plans,
            faults=faults,
            t0=parse_phase_t0,
            wall_ms=(time.monotonic() - parse_phase_t0) * 1000,
        )
        log.info(
            "Interpret: %d/%d reasoners produced a plan in %.0fms",
            len(interpreted.parseable),
            turn.n,
            interpreted.wall_ms,
        )
        turn.timing_detail["interpret"] = {
            "wall_ms": round(interpreted.wall_ms, 1),
            "per_reasoner_ms": [
                round(float(h.get("parse_ms") or 0.0), 1) for h in reasoners
            ],
        }
        if self._last_interpret_race is not None:
            turn.timing_detail["interpret_race"] = dict(self._last_interpret_race)
        return interpreted

    def _reuse_reasoners(
        self,
        turn: _Turn,
        *,
        reuse_reasoners: dict[int, Any],
        reuse_plans: dict[int, dict] | None,
    ) -> tuple[dict[int, InterpretOutput], list[dict], dict[int, dict]]:
        """A follow-on (delta) turn: skip the Interpret LLM and wrap the live
        persistent reasoners (each carrying its prior-turn transcript) as
        InterpretOutput so Ground and Ask continues the same conversation
        under the new intel. ``reuse_plans`` carries each reasoner's prior
        Interpret plan (target_noun, anchors, sam_concepts) so the concept
        union is stable."""
        reasoners: list[dict] = []
        outputs: dict[int, InterpretOutput] = {}
        plans: dict[int, dict] = {}
        for rid, reasoner in reuse_reasoners.items():
            plan = dict((reuse_plans or {}).get(rid) or {})
            outputs[rid] = InterpretOutput(
                plan=plan,
                reasoner=reasoner,
                instruction=turn.instruction,
                transcript=[],
            )
            plans[rid] = plan
            reasoners.append(_interpret_row(rid, None, plan, error=None, parse_ms=0.0))
        log.info(
            "Follow-on turn: reusing %d persistent reasoner(s) %s (Interpret "
            "skipped)",
            len(outputs),
            sorted(outputs.keys()),
        )
        return outputs, reasoners, plans

    def _run_interpret_parallel(
        self,
        *,
        instruction: str,
        tile_summary: str,
        evidence_brief: str,
        n: int,
        seed_base: int,
    ) -> tuple[dict[int, InterpretOutput], list[dict], dict[int, BaseException]]:
        """Run N Interpret reasoners in parallel under the Interpret deadline.

        Returns ``(interpret_outputs_by_rid, reasoners_meta, infra_faults)``
        where ``reasoners_meta`` is one :func:`_interpret_row` per reasoner,
        and ``infra_faults`` maps each reasoner whose call failed on the
        transport to that exception.
        """
        outputs: dict[int, InterpretOutput] = {}
        meta: list[dict] = [None] * n  # type: ignore[list-item]
        infra_faults: dict[int, BaseException] = {}

        def _seed(i: int) -> int:
            return (seed_base + i) & 0x7FFFFFFF

        def _run_one(
            i: int, cancel_event: threading.Event
        ) -> tuple[int, InterpretOutput | None, dict]:
            t0 = time.monotonic()
            seed = _seed(i)
            try:
                interpreted = run_interpret(
                    instruction=instruction,
                    tile_summary=tile_summary,
                    vllm_url=self.vllm_url,
                    reasoner_model=self.model,
                    api_key=self.api_key,
                    seed=seed,
                    reasoner_index=i,
                    evidence_brief=evidence_brief,
                    sensor_description=self.sensor_description,
                    cancel_event=cancel_event,
                )
            except Exception as e:
                if not drops_a_reasoner(e):
                    raise  # a defect or a host fault: the episode's, not this Reasoner's
                log.warning(
                    "reasoner %d Interpret failed: %s", i, summarise_exc(e), exc_info=True
                )
                if is_transient_infra(e):
                    infra_faults[i] = e
                parse_ms = round((time.monotonic() - t0) * 1000, 1)
                return i, None, _interpret_row(
                    i, seed, None, error=f"interpret: {e}", parse_ms=parse_ms
                )
            stub = _interpret_to_parse_tree_stub(interpreted.plan)
            log.info(
                "reasoner %d interpret: target_noun=%r habitat=%r sam_concepts=%d (%.0fms)",
                i,
                stub.get("target_noun", "?"),
                (stub.get("target_habitat") or "")[:80],
                len(stub.get("sam_concepts", [])),
                (time.monotonic() - t0) * 1000,
            )
            parse_ms = round((time.monotonic() - t0) * 1000, 1)
            return i, interpreted, _interpret_row(
                i, seed, interpreted.plan, error=None, parse_ms=parse_ms
            )

        def _on_cancel(idx: int, reason: str) -> tuple[int, None, dict]:
            return idx, None, _interpret_row(idx, _seed(idx), None, error=reason, parse_ms=0.0)

        def _on_worker_error(idx: int, exc: BaseException) -> tuple[int, None, dict]:
            # ``_run_one`` keeps every failure that is one Reasoner's; what
            # reaches here is the episode's, and it leaves the compile.
            raise exc

        race_results, race_summary = wait_all_under_deadline(
            label="interpret",
            items=list(range(n)),
            run_one=_run_one,
            on_cancel=_on_cancel,
            on_worker_error=_on_worker_error,
            is_valid=lambda r: r[1] is not None,
            deadline_s=self.interpret_deadline_s,
        )
        for idx in range(n):
            i, interpreted, h = race_results[idx]
            meta[i] = h
            if interpreted is not None:
                outputs[i] = interpreted
        self._last_interpret_race = race_summary
        return outputs, meta, infra_faults

    # ------------------------------------------------------------------
    # Stage 2: the concept union (Algorithm 1 line 4)
    # ------------------------------------------------------------------

    def _phase_concept_union(
        self,
        *,
        parseable: list[dict],
        stats_out: dict[str, float] | None = None,
    ) -> ConceptUnionResult:
        """Run the cross-reasoner concept unionizer.

        No SAM image-mode call runs before takeoff: CityNav protocol
        fairness requires the drone to discover features in flight, not
        from a privileged top-down peek. The concept-union string-dedup
        step feeds the SAM concept union forwarded to the runtime.

        When ``stats_out`` is provided, fills it with ``concept_union_ms``
        for telemetry.
        """
        per_reasoner_specs: dict[int, list[tuple[str, str]]] = {
            h["reasoner_id"]: extract_reasoner_concepts(h["parse_tree"])
            for h in parseable
        }
        proposals: dict[str, list[tuple[str, str]]] = {
            f"r{rid}": list(specs)
            for rid, specs in per_reasoner_specs.items()
            if specs
        }
        raw_count = sum(len(v) for v in proposals.values())

        union_builder = ConceptUnionBuilder()
        union_t0 = time.monotonic()
        union_result = union_builder.build(proposals)
        if stats_out is not None:
            stats_out["concept_union_ms"] = (time.monotonic() - union_t0) * 1000.0

        log.info(
            "Concept union: %d raw -> %d canonical",
            raw_count,
            len(union_result.union),
        )
        return union_result

    # ------------------------------------------------------------------
    # Stage 3: Ground and Ask, keeping the first M (Algorithm 1 lines 2–4)
    # ------------------------------------------------------------------

    def _phase_ground_and_ask(
        self,
        turn: _Turn,
        interpreted: _Interpreted,
        *,
        ctxs_by_rid: dict[int, ToolContext],
        sam_concept_union: list[str],
        delta_intel: str | None,
    ) -> tuple[list[dict], float]:
        """Race every parseable Reasoner through Ground and Ask, keeping the
        first M valid plans, and return one finalized record per Reasoner
        (by id) with the stage's wall time.

        Each Reasoner the transport lost lands in ``turn.lost``. A
        Reasoner Interpret could not parse gets a stub record; one the race
        culled is flagged ``cancelled`` (``cull_reason``), so the accounting
        tells a deliberate cull from a broken plan.
        """
        resolve_phase_t0 = time.monotonic()
        parseable = interpreted.parseable
        finalized = self._run_ground_and_ask_parallel(
            interpret_outputs=interpreted.outputs,
            ctxs_by_rid=ctxs_by_rid,
            parseable=parseable,
            parse_phase_t0=interpreted.t0,
            sam_concept_union=list(sam_concept_union),
            workdir=turn.workdir,
            delta_intel=delta_intel,
            infra_faults=turn.lost,
        )
        # Drain profile-only fields. Per-reasoner finalized
        # artefacts were already written greedily inside the
        # thread pool (they filter underscore-prefixed keys), so
        # there's no batch write here on the fresh-compile path.
        ms_by_rid = {
            int(f["reasoner_id"]): float(f.pop("_ground_and_ask_ms", 0.0))
            for f in finalized
        }
        resolve_phase_ms = (time.monotonic() - resolve_phase_t0) * 1000
        log.info(
            "Ground and Ask: %d reasoners in %.0fms",
            len(parseable),
            resolve_phase_ms,
        )
        # Greedy ground_and_ask snapshot in HID order (zeros for resume paths).
        per_reasoner_ms = [
            round(ms_by_rid.get(int(h["reasoner_id"]), 0.0), 1)
            for h in interpreted.reasoners
        ]
        turn.timing_detail["ground_and_ask"] = {
            "wall_ms": round(sum(per_reasoner_ms), 1),
            "per_reasoner_ms": per_reasoner_ms,
        }
        if self._last_ground_and_ask_race is not None:
            turn.timing_detail["ground_and_ask_race"] = dict(self._last_ground_and_ask_race)
        if self._last_keep_m_race is not None:
            turn.timing_detail["keep_m_race"] = dict(self._last_keep_m_race)

        # A Reasoner with no parse tree never entered the race; it gets a
        # stub, flagged when the race summary names it culled.
        culled = self._culled_rids()
        for h in interpreted.reasoners:
            if h.get("parse_tree"):
                continue
            if any(int(f["reasoner_id"]) == int(h["reasoner_id"]) for f in finalized):
                continue
            stub = {
                "reasoner_id": h["reasoner_id"],
                "seed": h.get("seed"),
                "program": None,
                "receipt": None,
                "error": h.get("error"),
            }
            if int(h["reasoner_id"]) in culled:
                stub["cancelled"] = True
                stub["cull_reason"] = "ground_and_ask_cancelled"
            finalized.append(stub)
        finalized.sort(key=lambda x: x["reasoner_id"])
        return finalized, resolve_phase_ms

    def _culled_rids(self) -> set[int]:
        """The Reasoners the keep-first-M race cancelled, read off its
        summary (authoritative: the in-memory records do not reliably carry
        the flag)."""
        race = self._last_keep_m_race or self._last_ground_and_ask_race or {}
        return {
            int(r)
            for r in (race.get("cancelled_reasoners") or race.get("cancelled_indices") or [])
        }

    def _run_ground_and_ask_parallel(
        self,
        *,
        interpret_outputs: dict[int, InterpretOutput],
        ctxs_by_rid: dict[int, ToolContext],
        parseable: list[dict],
        parse_phase_t0: float,
        workdir: CompileWorkdir | None = None,
        sam_concept_union: list[str] | None = None,
        delta_intel: str | None = None,
        infra_faults: dict[int, BaseException],
    ) -> list[dict]:
        """Run Ground and Ask in parallel for each reasoner.

        ``delta_intel`` (a follow-on operator report) is forwarded to
        every worker's :func:`run_ground_and_ask`; when set, each persistent
        reasoner continues its prior-turn conversation with the new intel
        before re-committing a tour plan. Each reasoner that fails on the
        transport (raising, or dropped after its own retries) lands in
        ``infra_faults`` under its id. Every record but the stub of a
        Reasoner with no Interpret is written as soon as it exists.
        """
        if not parseable:
            return []

        def _run_one(h: dict, cancel_event: threading.Event) -> dict:
            rid = h["reasoner_id"]
            interpreted = interpret_outputs.get(rid)
            if interpreted is None:
                return _unfinished_record(
                    h, rid=rid, summary="", error="interpret missing", ms=0.0
                )
            ctx = ctxs_by_rid[rid]
            t0 = time.monotonic()
            try:
                out = run_ground_and_ask(
                    interpreted,
                    ctx=ctx,
                    reasoner_id=rid,
                    cancel_event=cancel_event,
                    sam_concept_union=list(sam_concept_union or []),
                    delta_intel=delta_intel,
                )
            except CallCancelled:
                # Short-m@k cull: the race reached ``keep_m`` non-broken tour
                # plans (or hit the stage deadline) and tore down this
                # worker's in-flight LLM stream. This is the designed outcome
                # of short-m@k, not a crash, so it is logged at INFO with no
                # traceback and labelled ``cancelled``; its record carries no
                # observations, so the broken filter routes it out of the
                # alive set.
                log.info(
                    "reasoner %d Ground and Ask cancelled by short-m@k cull "
                    "(keep_m reached or stage deadline); expected, not an error",
                    rid,
                )
                record = _unfinished_record(
                    h,
                    rid=rid,
                    summary=interpreted.plan.get("rough_plan") or "",
                    error=None,
                    ms=(time.monotonic() - t0) * 1000.0,
                    cancelled=True,
                    cull_reason="ground_and_ask_cancelled",
                )
            except Exception as e:
                if not drops_a_reasoner(e):
                    raise  # a defect or a host fault: the episode's, not this Reasoner's
                ms = (time.monotonic() - t0) * 1000.0
                log.warning(
                    "reasoner %d Ground and Ask failed: %s; marking unresolved",
                    rid,
                    summarise_exc(e),
                    exc_info=True,
                )
                if is_transient_infra(e):
                    infra_faults[rid] = e
                record = _unfinished_record(
                    h,
                    rid=rid,
                    summary=interpreted.plan.get("rough_plan") or "",
                    error=f"ground_and_ask: {e}",
                    ms=ms,
                )
            else:
                ms = (time.monotonic() - t0) * 1000.0
                if out.get("infra_fault") is not None:
                    infra_faults[rid] = out["infra_fault"]
                record = _finalized_from_ground_and_ask(
                    h, interpreted, out, t_start=parse_phase_t0, ms=ms
                )
            _persist(workdir, record)
            return record

        def _on_cancel(h: dict, reason: str) -> dict:
            cancelled = _cancelled_record(h, reason=reason)
            _persist(workdir, cancelled)
            return cancelled

        return self._race_ground_and_ask(
            parseable=parseable, run_one=_run_one, on_cancel=_on_cancel
        )

    def _race_ground_and_ask(
        self,
        *,
        parseable: list[dict],
        run_one,
        on_cancel,
    ) -> list[dict]:
        """Run the Ground and Ask workers under the hard deadline: the first
        ``keep_m`` valid plans (:func:`_is_alive_finalized`) when M is set,
        else every worker to completion.

        Worker shape: ``run_one(h) -> finalized_dict`` with ``reasoner_id``
        and ``dropped`` / ``valid`` fields. Workers still running when the
        race ends get their HTTP stream torn down via ``cancel_event``.
        Returns the records in ``parseable`` order.
        """
        n_launch = len(parseable)
        if n_launch == 0:
            self._last_ground_and_ask_race = {
                "label": "ground_and_ask",
                "n_launch": 0,
                "deadline_s": float(self.ground_and_ask_deadline_s),
                "harvested_indices": [],
                "cancelled_indices": [],
                "reason": "empty",
            }
            return []

        def _on_worker_error(h: dict, exc: BaseException) -> dict:
            # The worker keeps every failure that is one Reasoner's; what
            # reaches here is the episode's, and it leaves the compile.
            raise exc

        def _is_valid(result: dict) -> bool:
            # A result is structurally valid for the race-harvest path iff
            # it did not raise and was not dropped. The broken filter
            # downstream owns the alive/broken partition.
            return not result.get("dropped") and not result.get("error")

        if self.keep_m is not None:
            results_by_idx, race_summary = wait_first_m_under_deadline(
                label="ground_and_ask",
                items=list(parseable),
                run_one=run_one,
                on_cancel=lambda h, reason: on_cancel(h, reason),
                on_worker_error=_on_worker_error,
                is_valid=_is_alive_finalized,
                deadline_s=self.ground_and_ask_deadline_s,
                keep_m=int(self.keep_m),
            )
        else:
            results_by_idx, race_summary = wait_all_under_deadline(
                label="ground_and_ask",
                items=list(parseable),
                run_one=run_one,
                on_cancel=lambda h, reason: on_cancel(h, reason),
                on_worker_error=_on_worker_error,
                is_valid=_is_valid,
                deadline_s=self.ground_and_ask_deadline_s,
            )
        # Preserve original parseable order so downstream HID-indexed lookups
        # (timing arrays, the broken filter) don't shift.
        ordered = [results_by_idx[i] for i in range(n_launch)]
        # Race summary keyed by parseable index; rewrite under reasoner_id
        # so downstream consumers don't need to know about the indirection.
        race_summary["harvested_reasoners"] = [
            int(parseable[i]["reasoner_id"])
            for i in race_summary.get("harvested_indices", [])
        ]
        race_summary["cancelled_reasoners"] = [
            int(parseable[i]["reasoner_id"])
            for i in race_summary.get("cancelled_indices", [])
        ]
        self._last_ground_and_ask_race = race_summary
        if self.keep_m is not None:
            self._last_keep_m_race = dict(race_summary)
        else:
            self._last_keep_m_race = None
        return ordered

    # ------------------------------------------------------------------
    # Stage 4: the broken-plan filter (Algorithm 1 line 4)
    # ------------------------------------------------------------------

    def _phase_broken_filter(self, *, finalized: list[dict], n: int) -> tuple[list[int], list[int]]:
        """Deterministic alive/broken partition over the finalized reasoners:
        ``(alive_rids, sorted broken_rids)``.

        A reasoner is broken iff it was dropped, has zero
        ``tour_plan_observations``, or every observation's ``question_ids``
        references zero leaves with a non-empty ``referent_fid`` on the
        question tree. Alive reasoners contribute observations to the tour
        synth. The runtime pilot (examiner + per-stop reasoner round) owns
        target-yes decisions against live perception evidence; the broken
        filter is the only pre-flight signal the tour synth needs. The
        Reasoners the race culled count as broken (their records carry no
        observations) and are logged apart from the genuinely broken.
        """
        plans = plans_from_tour_plans(finalized=finalized)
        alive_rids: list[int] = []
        broken_rids: list[int] = []
        for h, plan in zip(finalized, plans):
            rid = int(h["reasoner_id"])
            if h.get("dropped") or is_reasoner_plan_broken(plan):
                broken_rids.append(rid)
            else:
                alive_rids.append(rid)
        broken_set = set(broken_rids)
        culled = self._culled_rids()
        culled_rids = sorted(culled & broken_set)
        log.info(
            "Broken filter: %d alive, %d broken / %d culled (short-m@k) "
            "(alive=%s broken=%s culled=%s)",
            len(alive_rids),
            len(broken_rids) - len(culled_rids),
            len(culled_rids),
            alive_rids,
            sorted(broken_set - culled),
            culled_rids,
        )
        log.info(
            "Reasoners finalized: %d alive / %d broken / %d culled (short-m@k): %s / %d total",
            len(alive_rids),
            len(broken_set) - len(culled_rids),
            len(culled_rids),
            culled_rids,
            n,
        )
        return alive_rids, sorted(broken_set)

    # ------------------------------------------------------------------
    # Stage 5: tour synthesis (Algorithm 1 line 5)
    # ------------------------------------------------------------------

    def _phase_tour_synthesis(
        self,
        turn: _Turn,
        result: dict,
        *,
        finalized: list[dict],
        alive_rids: list[int],
        interpret_plans: dict[int, dict],
    ) -> None:
        """Synthesize the tour from the alive Reasoners' plans and write
        ``tour.json``; an empty tour marks ``result`` with
        ``error_kind="no_resolvable_observation"``.

        ``plans_from_tour_plans`` adapts each alive reasoner's
        ``submit_tour_plan`` output into a ``ReasonerPlan``; the synthesizer
        covers their observations with the fewest views and orders the
        stops by a shortest open path. A failure here raises: a CUDA
        out-of-memory as the infrastructure's (``CompileInfraError``), a host
        fault (a full disk under ``tour.json``) as it is, which the runner
        re-queues, and any other exception as the method's defect. Caught
        here, each read as an empty tour and a scored pre-flight abort.
        """
        try:
            tile_bounds = _tile_bounds(turn)
            tour_altitude_m = _tour_altitude_m(turn.inp)
            tour_cfg = TourSynthesizerConfig(altitude_m=float(tour_altitude_m))
            start_xy_for_tour = _tour_start_xy(turn.inp, tile_bounds)

            # ``alive_rids`` (from the broken filter) is the canonical set
            # of reasoners that contribute to the tour, in HID order, each
            # carrying its Interpret plan inline (the finalized record does
            # not).
            alive_rid_set = set(alive_rids)
            valid_finalized = [
                dict(h)
                for h in finalized
                if int(h.get("reasoner_id", -1)) in alive_rid_set
                and not h.get("dropped")
            ]
            for vh in valid_finalized:
                rid = vh.get("reasoner_id")
                if rid is None:
                    continue
                plan_from_interpret = (interpret_plans or {}).get(int(rid))
                if isinstance(plan_from_interpret, dict):
                    vh["plan"] = plan_from_interpret

            plans = plans_from_tour_plans(
                finalized=valid_finalized,
                intel_text=turn.instruction,
            )
            # Parallel per-reasoner target_noun list (for tour.json's
            # per_reasoner_plans section).
            target_nouns_by_plan: list[str | None] = []
            for vh in valid_finalized:
                plan_dict = vh.get("plan") if isinstance(vh.get("plan"), dict) else None
                tn = plan_dict.get("target_noun") if plan_dict else None
                target_nouns_by_plan.append(tn if isinstance(tn, str) else None)
            tour_stops = synthesize_tour(
                plans=plans,
                runtime_graph=turn.inp.graph,
                start_xy=start_xy_for_tour,
                bounds=tile_bounds,
                cell_size_m=float(turn.cell_size_m),
                cfg=tour_cfg,
                operator_text=turn.instruction,
                intel_text=turn.instruction,
                utility_text="",
                turn=int(turn.workdir.turn_id),
                start_altitude_m=getattr(turn.inp, "start_altitude_m", None),
                ortho_ground_z_m=getattr(turn.inp, "ortho_ground_z_m", None),
            )
            per_reasoner_plans = [
                reasoner_plan_to_dict(
                    plan,
                    target_noun=target_nouns_by_plan[i]
                    if i < len(target_nouns_by_plan)
                    else None,
                    runtime_graph=turn.inp.graph,
                    bounds=tile_bounds,
                    cell_size_m=float(turn.cell_size_m),
                    cfg=tour_cfg,
                )
                for i, plan in enumerate(plans)
            ]
            turn.workdir.write_tour(
                tour_stops,
                header={
                    "turn": int(turn.workdir.turn_id),
                    "operator_text": turn.instruction,
                    "intel_text": turn.instruction,
                    "utility_text": "",
                    "spatial_scope": None,
                    "altitude_m": float(tour_altitude_m),
                    "tile_bounds": list(tile_bounds),
                    "start_xy": list(start_xy_for_tour),
                    "ordering_policy": "shortest_hamiltonian_path",
                    "per_reasoner_plans": per_reasoner_plans,
                    "fallback_mode": (
                        "no_plans"
                        if not plans
                        else ("empty_after_synthesis" if not tour_stops else None)
                    ),
                },
            )
            if not tour_stops:
                _mark_no_resolvable_observation(result, plans, n_finalized=len(valid_finalized))
        except Exception as exc:
            if is_cuda_oom(exc):
                raise CompileInfraError(
                    f"pose-resolution CUDA fault: {exc}",
                    cause_tag="pose_resolution_oom",
                ) from exc
            raise


def _mark_no_resolvable_observation(result: dict, plans: list, *, n_finalized: int) -> None:
    """Mirror an empty tour onto the result as ``error_kind`` / ``reason``.

    Deliberately not ``error``: that key gates ``search_loop.py``'s
    ``last_intel_text`` update, so setting it on the empty-tour path would
    force the next frame to re-compile the same instruction against the
    same world state and produce the same empty result. The compile did run
    to completion; the empty tour is the result.
    """
    if not plans:
        detail = f"{n_finalized} finalized; plans_from_tour_plans yielded none"
    else:
        broken = sum(1 for p in plans if is_reasoner_plan_broken(p))
        detail = f"{broken}/{len(plans)} reasoners broken"
    result["error_kind"] = "no_resolvable_observation"
    result["reason"] = detail
    result.setdefault("warnings", []).append(f"no_resolvable_observation: {detail}")
    log.warning(
        "tour synthesis emitted no stops [no_resolvable_observation]: %s",
        detail,
    )
