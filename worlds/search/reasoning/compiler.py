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
     (:func:`run_ground_and_ask`); the first M valid plans are
     kept and the rest cancelled on the wire (``race.py``).
  4. Broken-plan filter (:meth:`~WorldsCompiler._phase_broken_filter`,
     line 4): a plan whose observations reach no grounded question is
     broken (``tour_synth.is_reasoner_plan_broken``); with none alive the
     runtime aborts before flight.
  5. Tour synthesis (:meth:`~WorldsCompiler._phase_tour_synthesis`, line 5):
     the alive plans' observations, covered along the shortest open path
     and ordered as one (``tour_synth.synthesize_tour``), written to
     ``tour.json``.

Deterministic validators police every structured commit. When the runner sets the compiler's ``workdir`` (each attempt's
directory), each Reasoner's finalized record is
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

from worlds.llm.endpoint_spec import DEFAULT_REASONER_URL
from worlds.llm.http import CallCancelled
from worlds.search.llm.tools import ToolContext
from worlds.search.loop_state import SearchLoopConfig
from worlds.search.protocol import CompilerInput
from worlds.search.reasoning.concept_union import (
    ConceptUnionBuilder,
    ConceptUnionResult,
    extract_reasoner_concepts,
)
from worlds.search.reasoning.ask import expected_anchor_names, run_ask
from worlds.search.reasoning.errors import (
    CompileInfraError,
    ReasonerDropped,
    drops_a_reasoner,
    is_transient_infra,
    summarise_exc,
)
from worlds.search.reasoning.ground import run_ground
from worlds.search.reasoning.interpret import (
    InterpretOutput,
    build_tile_summary,
    render_evidence_brief,
    run_interpret,
)
from worlds.search.reasoning.race import wait_first_m_under_deadline
from worlds.search.reasoning.tour_synth import (
    is_reasoner_plan_broken,
    plans_from_tour_plans,
    reasoner_plan_to_dict,
    synthesize_tour,
)
from worlds.search.reasoning.workdir import CompileWorkdir

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# The records a compile hands on
# ---------------------------------------------------------------------------


def _interpret_to_parse_tree_stub(interpret_plan: dict) -> dict:
    """Adapt an Interpret plan into the parse_tree-shaped dict a compile's
    records carry: the concept union (``extract_reasoner_concepts``), the
    finalized record ``worlds.search.resume`` restores a compile from, and
    the run log read ``target_noun`` and ``sam_concepts`` off it.
    """
    return {
        "target_noun": interpret_plan.get("target_noun") or "",
        "target_habitat": interpret_plan.get("target_habitat") or "",
        "sam_concepts": list(interpret_plan.get("sam_concepts") or []),
    }


def _interpret_row(rid: int, seed: int | None, plan: dict | None, *, error: str | None) -> dict:
    """One Reasoner's row out of Interpret: its parse tree (``None`` when
    Interpret failed, with ``error`` saying why)."""
    return {
        "reasoner_id": rid,
        "seed": seed,
        "parse_tree": _interpret_to_parse_tree_stub(plan) if plan is not None else None,
        "error": error,
    }


def _finalize_reasoner(
    reasoner_id: int,
    interpret_plan: dict,
    *,
    seed: int | None,
) -> dict:
    """Assemble the per-reasoner finalized dict consumed by the
    broken filter, tour synth, and runtime."""
    parse_tree_view = _interpret_to_parse_tree_stub(interpret_plan)
    return {
        "reasoner_id": reasoner_id,
        "seed": seed,
        "parse_tree": parse_tree_view,
        "receipt": {
            "target_noun": interpret_plan.get("target_noun") or "",
            "target_habitat": interpret_plan.get("target_habitat") or "",
        },
        "error": None,
    }


def _unfinished_record(h: dict, *, rid: Any, error: str) -> dict:
    """The record of a Reasoner whose Ground and Ask produced no plan: it
    raised, or had no Interpret to continue. It carries no observations,
    so the broken filter drops it."""
    return {
        "reasoner_id": rid,
        "seed": h.get("seed"),
        "error": error,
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
        "tour_plan_receipt": None,
    }


def run_ground_and_ask(
    interpreted: InterpretOutput,
    *,
    ctx: ToolContext,
    reasoner_id: int,
    seed: int | None = None,
    cancel_event: threading.Event | None = None,
    sam_concept_union: list[str] | None = None,
    delta_intel: str | None = None,
    examiner_enabled: bool,
) -> tuple[dict, BaseException | None]:
    """Run Ground (``ground.run_ground``, Algorithm 1 line 2) and then Ask
    (``ask.run_ask``, line 3) on the Reasoner Interpret built, and return
    its finalized record with the transport fault that dropped it (``None``
    when none did).

    ``ctx`` is the per-reasoner tool context over the one world-state
    graph (prebake seed plus any in-flight detections the SAM pass
    upserted), so ``search_features`` / ``get_feature_context`` return
    the provenance-tagged surface the reasoner queries.

    When ``delta_intel`` is set this is a follow-on operator turn: the
    reasoner is the live persistent agent from a prior compile and already
    carries that turn's full transcript, so the new intel is appended as
    a continuation before the Ground tools packet. The reasoner is free to
    re-query the (now evidence-enriched) graph, resolve what it can,
    answer earlier questions, raise new ones, and re-commit a tour plan
    that reflects both turns. Single-turn calls leave ``delta_intel`` None.

    The record carries the accepted plan's receipt, its observations and
    question forest (the Examiner grades the leaves at the stops, and the
    Reasoner reads the forest back in every stop packet), and the live
    Reasoner with its Interpret plan under underscore keys the workdir
    writer drops (the search loop arms the stops from them, and a follow-on
    turn rebuilds an ``InterpretOutput`` from them without re-running
    Interpret). A stage that drops the Reasoner leaves ``dropped`` /
    ``dropped_reason`` and no observations, which the broken filter drops;
    the fault returned beside it is the drop itself when the transport
    caused it, so the compiler can tell an outage from a Reasoner that
    failed on its own output.
    """
    reasoner = interpreted.reasoner
    # Refresh the reasoner's per-slot cancel hook for this Ground and Ask race.
    # The Interpret race owned an earlier event that is now done with;
    # the persistent reasoner instance carries forward across stages, so
    # we rebind it to the fresh slot event the Ground and Ask race issued.
    reasoner.cancel_event = cancel_event
    rid_tag = f"r{reasoner_id}"
    expected_anchors = expected_anchor_names(interpreted.plan)
    dropped: ReasonerDropped | None = None
    try:
        grounded = run_ground(
            reasoner,
            ctx=ctx,
            rid_tag=rid_tag,
            n_anchors=len(expected_anchors),
            delta_intel=delta_intel,
            examiner_enabled=examiner_enabled,
        )
        plan = run_ask(
            reasoner,
            grounded=grounded,
            expected_anchors=expected_anchors,
            sam_concept_union=sam_concept_union,
            rid_tag=rid_tag,
            examiner_enabled=examiner_enabled,
        )
        receipt, observations, questions = plan.receipt, plan.observations, plan.questions
    except ReasonerDropped as drop:
        log.warning("%s dropped: %s", rid_tag, drop.reason)
        dropped = drop
        receipt, observations, questions = None, [], []
    finalized = _finalize_reasoner(reasoner_id, interpreted.plan, seed=seed)
    finalized["tour_plan_receipt"] = receipt
    finalized["tour_plan_observations"] = observations
    finalized["questions"] = list(questions)
    if reasoner is not None:
        finalized["_persistent_reasoner"] = reasoner
        finalized["_interpret_plan"] = dict(interpreted.plan)
    if dropped is None:
        return finalized, None
    finalized["dropped"] = True
    finalized["dropped_reason"] = dropped.reason
    finalized["error"] = f"dropped: {dropped.reason}"
    # The drop is raised ``from`` the last transport error when the
    # transport caused it.
    return finalized, dropped if is_transient_infra(dropped) else None


def _is_alive_finalized(result: dict) -> bool:
    """The keep-first-M race's validity test: a record whose tour plan
    reaches a grounded question (the broken filter's rule), so the M kept
    are M usable plans, not just M structurally valid records."""
    if not result or result.get("dropped") or result.get("error"):
        return False
    # A record that reached here passed Ask's validators; a raise reading its
    # plan is a defect, and it leaves the race (``race._abandon``).
    return not is_reasoner_plan_broken(plans_from_tour_plans(finalized=[result])[0])


# ---------------------------------------------------------------------------
# A compile's inputs and its empty results
# ---------------------------------------------------------------------------


def _resolve_vllm(model: str | None) -> tuple[str, str, str]:
    """Resolve (model, base_url, api_key) from the environment endpoint
    discovery exports when not supplied."""
    base_url = os.environ.get("LLM_BASE_URL", DEFAULT_REASONER_URL)
    api_key = os.environ.get("LLM_API_KEY", "EMPTY")
    resolved_model = model or os.environ["LLM_MODEL"]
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
    error_kind: str,
    launch_l: int = 0,
    reason: str | None = None,
) -> dict:
    """Return a minimal result dict when no reasoner produced a tour.

    ``error_kind`` is the stable tag (e.g. ``"no_instruction"``,
    ``"interpret_all_failed"``) the pre-flight gate reads as the abort's
    reason; ``launch_l`` is how many Reasoners the compile launched.
    ``reason`` is a short tail (e.g. ``"5/5 reasoners broken"``) for the
    warn log.
    """
    if reason:
        log.warning("compile aborted [%s]: %s (%s)", error_kind, error, reason)
    else:
        log.warning("compile aborted [%s]: %s", error_kind, error)
    return {
        "reasoners": [],
        "ensemble": {
            "launch_l": int(launch_l),
            "alive_rids": [],
            "broken_rids": [],
        },
        "receipt": None,
        "error": error,
        "error_kind": error_kind,
    }


@dataclass
class _Turn:
    """One compile turn: its input, the instruction, and what the turn
    resets."""

    inp: CompilerInput
    instruction: str
    #: L, the Reasoners a fresh turn launches.
    n: int
    seed_base: int
    workdir: CompileWorkdir
    tool_result_cache: dict
    tool_cache_counters: dict
    #: The Reasoners the transport lost, by id, at Interpret or at Ground
    #: and Ask: the fault that took each.
    lost: dict[int, BaseException] = field(default_factory=dict)


@dataclass
class _Interpreted:
    """What the Interpret stage hands on: the live Reasoners by id, one row
    per Reasoner (its parse tree, or the error), the plans by id, and the
    Reasoners whose call failed on the transport."""

    outputs: dict[int, InterpretOutput]
    reasoners: list[dict]
    plans: dict[int, dict]
    faults: dict[int, BaseException]

    @property
    def parseable(self) -> list[dict]:
        """The rows of the Reasoners whose Interpret produced a plan."""
        return [h for h in self.reasoners if h.get("parse_tree")]


def _best_record(finalized: list[dict], alive_rids: list[int]) -> dict:
    """The best Reasoner's record: the lowest alive reasoner_id (a
    deterministic tie-break), else the first record (no plan is alive, and
    the runtime's pre-flight gate aborts before takeoff). Ground and Ask
    returns one record per parseable Reasoner, so ``finalized`` is never
    empty here."""
    if alive_rids:
        best_rid_int = min(alive_rids)
        return next(h for h in finalized if int(h["reasoner_id"]) == best_rid_int)
    return finalized[0]


# ---------------------------------------------------------------------------
# Compiler
# ---------------------------------------------------------------------------


def ensemble_sizes(launch_l: int | None = None, keep_m: int | None = None) -> tuple[int, int]:
    """L and M as a compile runs them: the arguments, else
    ``SEARCH_LAUNCH_L`` (5) and ``SEARCH_KEEP_M`` (L).

    M is the keep-first-M cull at the tour-plan commitment boundary
    (short-m@k, arXiv 2505.17813: of k samples run in parallel, keep the
    first m to finish): ``_race_ground_and_ask`` returns as soon as M
    Reasoners commit a non-broken tour plan, and the remaining slots get
    their HTTP stream torn down. Raises ``ValueError`` on a value that is
    not an integer and on an M outside ``[1, L]``."""
    raw_l = launch_l if launch_l is not None else os.environ.get("SEARCH_LAUNCH_L", 5)
    raw_m = keep_m if keep_m is not None else os.environ.get("SEARCH_KEEP_M")
    try:
        n_launch = int(raw_l)
        n_keep = n_launch if raw_m is None else int(raw_m)
    except (TypeError, ValueError):
        raise ValueError(
            f"SEARCH_LAUNCH_L={raw_l!r} / SEARCH_KEEP_M={raw_m!r}: not an integer"
        ) from None
    if not 1 <= n_keep <= n_launch:
        raise ValueError(
            f"keep_m (SEARCH_KEEP_M={n_keep}) must lie in [1, launch_l] "
            f"(SEARCH_LAUNCH_L={n_launch})"
        )
    return n_launch, n_keep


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
        env_interpret_deadline = os.environ.get("SEARCH_INTERPRET_DEADLINE_S")
        env_ground_and_ask_deadline = os.environ.get("SEARCH_GROUND_AND_ASK_DEADLINE_S")
        self.launch_l, self.keep_m = ensemble_sizes(launch_l, keep_m)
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
        self.sensor_description = sensor_description or ""
        # The arm's Examiner switch (``SEARCH_EXAMINER``): the stage packets
        # promise an Examiner only in an arm that runs one.
        self.examiner_enabled = SearchLoopConfig.from_env().examiner_enabled
        # The attempt directory the runner points each episode at, before
        # its first compile.
        self.workdir: Path | None = None
        self._last_ground_and_ask_race: dict | None = None
        self._last_interpret_race: dict | None = None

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
    ) -> dict:
        """Run one compile turn.

        ``reuse_reasoners`` + ``delta_intel`` drive a follow-on (delta) turn:
        instead of spawning fresh Interpret reasoners, the live persistent
        reasoners are wrapped as ``InterpretOutput`` (Interpret LLM skipped) and
        ``delta_intel`` is fed into each reasoner's Ground-and-Ask continuation so it
        updates its belief and re-commits a tour plan. The cheap concept
        union, ctx build, broken filter, and tour synthesis all run
        unchanged. Single-turn calls leave all three None.
        """
        if self.workdir is None:
            raise RuntimeError(
                "WorldsCompiler.workdir is unset: point it at the attempt directory "
                "before a compile, where the turn's records and tour are written"
            )
        instruction = str((inp.mission or {}).get("instruction") or "").strip()
        if not instruction:
            return _empty_result("no instruction in mission", error_kind="no_instruction")

        turn = self._open_turn(inp, instruction=instruction)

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
                launch_l=turn.n,
                reason=f"{turn.n}/{turn.n} Interpret workers errored",
            )

        # Line 4: the concept union, frozen for the episode.
        union_result = self._phase_concept_union(parseable=parseable)

        # Lines 2–4: Ground and Ask, the first M valid plans kept.
        finalized = self._phase_ground_and_ask(
            turn,
            interpreted,
            sam_concept_union=list(union_result.union),
            delta_intel=delta_intel,
        )

        # Line 4: the broken-plan filter.
        alive_rids, broken_rids = self._phase_broken_filter(finalized=finalized)
        if not alive_rids:
            _raise_if_the_serve_cost_the_compile(turn.lost, turn.n, "Ground and Ask")
        if turn.lost:
            log.warning(
                "compile: %d of %d Reasoners lost to the transport (%s); %d alive",
                len(turn.lost), turn.n, sorted(turn.lost), len(alive_rids),
            )

        best = _best_record(finalized, alive_rids)

        log.info(
            "tool cache: %d hits / %d misses",
            int(turn.tool_cache_counters.get("hits", 0)),
            int(turn.tool_cache_counters.get("misses", 0)),
        )
        result = {
            "reasoners": finalized,
            "ensemble": {
                "launch_l": turn.n,
                "alive_rids": list(alive_rids),
                "broken_rids": list(broken_rids),
                # The Reasoners the transport lost; the row counts them.
                "lost_to_transport_rids": sorted(turn.lost),
            },
            "receipt": best.get("receipt"),
            "sam_concepts_union": list(union_result.union),
        }

        # Line 5: the shared tour.
        self._phase_tour_synthesis(
            turn,
            result,
            finalized=finalized,
            alive_rids=alive_rids,
            interpret_plans=interpreted.plans,
        )
        return result

    def _open_turn(
        self,
        inp: CompilerInput,
        *,
        instruction: str,
    ) -> _Turn:
        """Read the turn's inputs and reset what the last turn left: the race
        summaries, the seed base, the tool-result memo."""
        # The Find/Inspect memo lives for this one pass: a pass reads one
        # graph state from one pose, and nothing the memo holds reaches a
        # later compile or a later episode this worker flies.
        # The counters dict is shared with every ``ToolContext`` built below
        # so ``tool_answer``'s increments land here.
        self._last_ground_and_ask_race = None
        self._last_interpret_race = None
        env_seed_base = os.environ.get("SEARCH_SEED_BASE")
        if env_seed_base is not None:
            seed_base = int(env_seed_base) & 0xFFFFFFFF
        else:
            seed_base = time.time_ns() & 0xFFFFFFFF
        turn = _Turn(
            inp=inp,
            instruction=instruction,
            # ``n`` is the launch count L (fresh-context reasoners spawned
            # for Interpret). Interpret, then Ground and Ask, each run their
            # own race over those workers, with their own deadline.
            n=self.launch_l,
            seed_base=seed_base,
            workdir=CompileWorkdir(self.workdir, int(inp.step_idx)),
            tool_result_cache={},
            tool_cache_counters={"hits": 0, "misses": 0},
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
            features=inp.features,
            tile_name=inp.tile_name,
            graph=inp.graph,
            robot_pose=inp.robot_pose,
            tile_origin_xy=inp.tile_origin_xy,
            cell_size_m=float(inp.cell_size_m),
            tool_result_cache=turn.tool_result_cache,
            tool_cache_counters=turn.tool_cache_counters,
        )

    # ------------------------------------------------------------------
    # Interpret (Algorithm 1 lines 1–2)
    # ------------------------------------------------------------------

    def _phase_interpret(
        self,
        turn: _Turn,
        *,
        reuse_reasoners: dict[int, Any] | None,
        reuse_plans: dict[int, dict] | None,
    ) -> _Interpreted:
        """Launch L Reasoners through Interpret in parallel under the
        Interpret deadline, or, on a follow-on turn, re-arm the live ones
        without an Interpret call. Each Reasoner whose call failed on the
        transport lands in the result's ``faults`` under its id."""
        evidence_log = list(turn.inp.evidence_log)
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
                grid_shape=(int(turn.inp.grid_shape[0]), int(turn.inp.grid_shape[1])),
                graph=turn.inp.graph,
                cell_size_m=float(turn.inp.cell_size_m),
            )

            def _seed(i: int) -> int:
                return (turn.seed_base + i) & 0x7FFFFFFF

            def _run_one(
                i: int, cancel_event: threading.Event
            ) -> tuple[int, InterpretOutput | None, dict]:
                t0 = time.monotonic()
                seed = _seed(i)
                try:
                    interpreted = run_interpret(
                        instruction=turn.instruction,
                        tile_summary=tile_summary,
                        vllm_url=self.vllm_url,
                        reasoner_model=self.model,
                        api_key=self.api_key,
                        seed=seed,
                        reasoner_index=i,
                        evidence_brief=evidence_brief,
                        sensor_description=self.sensor_description,
                        cancel_event=cancel_event,
                        examiner_enabled=self.examiner_enabled,
                    )
                except Exception as e:
                    if not drops_a_reasoner(e):
                        raise  # a defect or a host fault: the episode's, not this Reasoner's
                    log.warning(
                        "reasoner %d Interpret failed: %s", i, summarise_exc(e), exc_info=True
                    )
                    if is_transient_infra(e):
                        faults[i] = e
                    return i, None, _interpret_row(i, seed, None, error=f"interpret: {e}")
                stub = _interpret_to_parse_tree_stub(interpreted.plan)
                log.info(
                    "reasoner %d interpret: target_noun=%r habitat=%r sam_concepts=%d (%.0fms)",
                    i,
                    stub.get("target_noun", "?"),
                    (stub.get("target_habitat") or "")[:80],
                    len(stub.get("sam_concepts", [])),
                    (time.monotonic() - t0) * 1000,
                )
                return i, interpreted, _interpret_row(i, seed, interpreted.plan, error=None)

            race_results, self._last_interpret_race = wait_first_m_under_deadline(
                label="interpret",
                items=list(range(turn.n)),
                run_one=_run_one,
                on_cancel=lambda idx, reason: (
                    idx, None, _interpret_row(idx, _seed(idx), None, error=reason)
                ),
                is_valid=lambda r: r[1] is not None,
                deadline_s=self.interpret_deadline_s,
                keep_m=None,
            )
            rows = [race_results[i] for i in range(turn.n)]
            reasoners = [h for _, _, h in rows]
            outputs = {i: out for i, out, _ in rows if out is not None}
            plans = {rid: s.plan for rid, s in outputs.items()}
        interpreted = _Interpreted(outputs=outputs, reasoners=reasoners, plans=plans, faults=faults)
        log.info(
            "Interpret: %d/%d reasoners produced a plan in %.0fms",
            len(interpreted.parseable),
            turn.n,
            (time.monotonic() - parse_phase_t0) * 1000,
        )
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
            )
            plans[rid] = plan
            reasoners.append(_interpret_row(rid, None, plan, error=None))
        log.info(
            "Follow-on turn: reusing %d persistent reasoner(s) %s (Interpret "
            "skipped)",
            len(outputs),
            sorted(outputs.keys()),
        )
        return outputs, reasoners, plans

    # ------------------------------------------------------------------
    # The concept union (Algorithm 1 line 4)
    # ------------------------------------------------------------------

    def _phase_concept_union(
        self,
        *,
        parseable: list[dict],
    ) -> ConceptUnionResult:
        """Run the cross-reasoner concept unionizer.

        No SAM image-mode call runs before takeoff: CityNav protocol
        fairness requires the drone to discover features in flight, not
        from a privileged top-down peek. The concept-union string-dedup
        step feeds the SAM concept union forwarded to the runtime.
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

        union_result = ConceptUnionBuilder().build(proposals)

        log.info(
            "Concept union: %d raw -> %d canonical",
            raw_count,
            len(union_result.union),
        )
        return union_result

    # ------------------------------------------------------------------
    # Ground and Ask, keeping the first M (Algorithm 1 lines 2–4)
    # ------------------------------------------------------------------

    def _phase_ground_and_ask(
        self,
        turn: _Turn,
        interpreted: _Interpreted,
        *,
        sam_concept_union: list[str],
        delta_intel: str | None,
    ) -> list[dict]:
        """Race every parseable Reasoner through Ground and Ask under the
        hard deadline, keeping the first ``keep_m`` valid plans
        (:func:`_is_alive_finalized`), and return one finalized record per
        Reasoner (by id).

        Each Reasoner runs on its own tool context over the one shared
        world-state graph. ``delta_intel`` (a follow-on operator report) is
        forwarded to every worker's :func:`run_ground_and_ask`; when set,
        each persistent reasoner continues its prior-turn conversation with
        the new intel before re-committing a tour plan. Workers still
        running when the race ends get their HTTP stream torn down via
        ``cancel_event``.

        Each Reasoner the transport lost (raising, or dropped after its own
        retries) lands in ``turn.lost``. A Reasoner Interpret could not
        parse gets a stub record; one the race culled carries the race's
        ``dropped_reason`` (``first_m`` or ``deadline_reached``), so the
        accounting tells a deliberate cull from a broken plan. Every record
        but the stub of a Reasoner with no Interpret is written once the
        race ends, as the race left it: a straggler that finishes after its
        cull never overwrites its culled record.
        """
        t0 = time.monotonic()
        parseable = interpreted.parseable
        ctxs_by_rid = {h["reasoner_id"]: self._tool_context(turn) for h in parseable}

        def _run_one(h: dict, cancel_event: threading.Event) -> dict:
            rid = h["reasoner_id"]
            try:
                record, fault = run_ground_and_ask(
                    interpreted.outputs[rid],
                    ctx=ctxs_by_rid[rid],
                    reasoner_id=rid,
                    seed=h.get("seed"),
                    cancel_event=cancel_event,
                    sam_concept_union=sam_concept_union,
                    delta_intel=delta_intel,
                    examiner_enabled=self.examiner_enabled,
                )
            except CallCancelled:
                # Short-m@k cull: the race reached ``keep_m`` valid tour
                # plans (or hit the stage deadline), recorded this slot as
                # culled (``on_cancel``) and tore down its in-flight stream.
                # The designed outcome, not a crash; what the worker returns
                # now is discarded.
                log.info(
                    "reasoner %d Ground and Ask cancelled by short-m@k cull "
                    "(keep_m reached or stage deadline); expected, not an error",
                    rid,
                )
                return {}
            except Exception as e:
                if not drops_a_reasoner(e):
                    raise  # a defect or a host fault: the episode's, not this Reasoner's
                log.warning(
                    "reasoner %d Ground and Ask failed: %s; marking unresolved",
                    rid,
                    summarise_exc(e),
                    exc_info=True,
                )
                if is_transient_infra(e):
                    turn.lost[rid] = e
                return _unfinished_record(h, rid=rid, error=f"ground_and_ask: {e}")
            if fault is not None:
                turn.lost[rid] = fault
            return record

        results_by_idx, race_summary = wait_first_m_under_deadline(
            label="ground_and_ask",
            items=list(parseable),
            run_one=_run_one,
            on_cancel=lambda h, reason: _cancelled_record(h, reason=reason),
            is_valid=_is_alive_finalized,
            deadline_s=self.ground_and_ask_deadline_s,
            keep_m=int(self.keep_m),
        )
        # Keep parseable order, so the broken filter reads results by index.
        finalized = [results_by_idx[i] for i in range(len(parseable))]
        # The race summary is keyed by parseable index; name the Reasoners.
        for key, idx_key in (
            ("harvested_reasoners", "harvested_indices"),
            ("cancelled_reasoners", "cancelled_indices"),
            ("finished_reasoners", "finish_order"),
        ):
            race_summary[key] = [int(parseable[i]["reasoner_id"]) for i in race_summary[idx_key]]
        self._last_ground_and_ask_race = race_summary
        # A failed write raises: a full or stale disk is the host's
        # (``errors.is_host_fault``, the episode re-queued) and anything else
        # a defect, never a record silently missing from the attempt.
        for record in finalized:
            turn.workdir.write_one_finalized(record)
        turn.workdir.write_races({
            "interpret": self._last_interpret_race,
            "ground_and_ask": self._last_ground_and_ask_race,
        })
        log.info(
            "Ground and Ask: %d reasoners in %.0fms",
            len(parseable),
            (time.monotonic() - t0) * 1000,
        )

        # A Reasoner with no parse tree never entered the race; it gets a
        # stub.
        for h in interpreted.reasoners:
            if not h.get("parse_tree"):
                finalized.append(_unfinished_record(h, rid=h["reasoner_id"], error=h.get("error")))
        finalized.sort(key=lambda x: x["reasoner_id"])
        return finalized

    # ------------------------------------------------------------------
    # The broken-plan filter (Algorithm 1 line 4)
    # ------------------------------------------------------------------

    def _phase_broken_filter(self, *, finalized: list[dict]) -> tuple[list[int], list[int]]:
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
        # The Reasoners the keep-first-M race cancelled.
        culled = {int(r) for r in self._last_ground_and_ask_race["cancelled_reasoners"]}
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
        return alive_rids, sorted(broken_set)

    # ------------------------------------------------------------------
    # Tour synthesis (Algorithm 1 line 5)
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

        ``plans_from_tour_plans`` adapts each alive reasoner's tour plan
        into a ``ReasonerPlan``; the synthesizer covers their observations
        along the shortest open path and orders the stops as one. A failure
        here raises: a host fault (a full disk under ``tour.json``) as it is,
        which the runner re-queues, and any other exception as the method's
        defect.
        """
        inp = turn.inp
        grid_h, grid_w = int(inp.grid_shape[0]), int(inp.grid_shape[1])
        tile_x0, tile_y0 = float(inp.tile_origin_xy[0]), float(inp.tile_origin_xy[1])
        cell_size_m = float(inp.cell_size_m)
        tile_bounds = (
            tile_x0, tile_y0, tile_x0 + grid_w * cell_size_m, tile_y0 + grid_h * cell_size_m
        )
        start_xy_for_tour = (float(inp.robot_pose.x), float(inp.robot_pose.y))

        # ``alive_rids`` (from the broken filter) is the canonical set
        # of reasoners that contribute to the tour, in reasoner-id order, each
        # carrying its Interpret plan inline (the finalized record does
        # not).
        alive_rid_set = set(alive_rids)
        valid_finalized = [
            dict(h)
            for h in finalized
            if int(h.get("reasoner_id", -1)) in alive_rid_set
        ]
        for vh in valid_finalized:
            plan_from_interpret = (interpret_plans or {}).get(int(vh["reasoner_id"]))
            if isinstance(plan_from_interpret, dict):
                vh["plan"] = plan_from_interpret

        plans = plans_from_tour_plans(finalized=valid_finalized)
        # Parallel per-reasoner target_noun list (for tour.json's
        # per_reasoner_plans section).
        target_nouns_by_plan: list[str | None] = []
        for vh in valid_finalized:
            plan_dict = vh.get("plan") if isinstance(vh.get("plan"), dict) else None
            tn = plan_dict.get("target_noun") if plan_dict else None
            target_nouns_by_plan.append(tn if isinstance(tn, str) else None)
        tour_stops = synthesize_tour(
            plans=plans,
            runtime_graph=inp.graph,
            start_xy=start_xy_for_tour,
            bounds=tile_bounds,
            cell_size_m=cell_size_m,
            altitude_m=float(inp.start_altitude_m),
            ortho_ground_z_m=inp.ortho_ground_z_m,
        )
        per_reasoner_plans = [
            reasoner_plan_to_dict(plan, target_noun=target_noun)
            for plan, target_noun in zip(plans, target_nouns_by_plan, strict=True)
        ]
        turn.workdir.write_tour(
            tour_stops,
            header={
                "operator_text": turn.instruction,
                "per_reasoner_plans": per_reasoner_plans,
            },
        )
        if not tour_stops:
            _mark_no_resolvable_observation(result, plans)


def _mark_no_resolvable_observation(result: dict, plans: list) -> None:
    """Mirror an empty tour onto the result as ``error_kind``.

    Sets ``error_kind``; ``error`` gates ``compile_turn.arm_reasoners``'s
    ``last_intel_text`` update, and an empty tour is a completed compile.
    """
    if not plans:
        detail = "0 finalized; plans_from_tour_plans yielded none"
    else:
        broken = sum(1 for p in plans if is_reasoner_plan_broken(p))
        detail = f"{broken}/{len(plans)} reasoners broken"
    result["error_kind"] = "no_resolvable_observation"
    log.warning(
        "tour synthesis emitted no stops [no_resolvable_observation]: %s",
        detail,
    )
