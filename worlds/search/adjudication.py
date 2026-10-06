"""The Judge at tour end, the ladder below it, and the record of every pass.

Algorithm 1 lines 11-15 and §III-C, Adjudication. After each pass a single
Judge reads every alive Reasoner's latest ranking, every Examiner verdict
and the graph around the objects they name, and either commits a graph
object with a world position (line 11) or asks for another pass over the
objects it names (line 14), at most ``judge_max_extensions`` times before
its next call may only commit (line 12). An extension that names no object
the graph places adds no stop, so the forced pass answers at once.

When the Judge gives no valid answer, names no fid, or names one that does
not ground, the commit falls down a deterministic ladder (line 15, "validate
target; apply fallback if needed"; worlds/README.md §4, "The commit"):

1. ``reasoned_constrained``: the Judge re-run with ``target_fid`` closed to
   the candidates that ground (the paper's "re-run under tighter
   constraints");
2. ``rank0_consensus``: the object most Reasoners rank first;
3. ``rank0_then_groundwalk``: every Reasoner's rank 0, then every rank 1,
   ..., then the objects the Examiner named, the first that grounds;
4. ``preflight_binding`` / ``preflight_leaf``: the lowest-id Reasoner's
   first grounded binding candidate, else its first grounded question leaf
   (the paper's "best-ranked candidate before flight").

A Reasoner that recorded no ranking at any stop is read, by the Judge and
by steps 1-3, at its pre-flight ranking (its target binding's candidates in
order). A pass with no Examiner verdict, no sweep record and no ranking,
pre-flight ones included, goes straight to step 4. Every pass, whichever
tier answered, is recorded by :func:`write_judge_decision` with its
``commit_path`` stamped (``judge``, or ``<reason>:<tier>``).

``SearchLoop.judge_tour_end`` is the entry point; it hands this module the
loop's state and lock, its config, the serve's endpoint, and two readings of
the map frame: ``world_xy`` (where a graph object grounds, taking the lock
itself) and ``place`` (where a grid centroid stands).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

from worlds.search.commit_decision import (
    commit_decision_path,
    is_commit,
    stamp_commit_path,
    write_commit_decision,
)
from worlds.search.stop_round import candidate_belief_to_dict

log = logging.getLogger(__name__)

WorldXY = Callable[[str], "tuple[float, float] | None"]


@dataclass(frozen=True)
class _PassInputs:
    """What one pass through the Judge reads, taken under the loop's lock."""

    examiner_verdicts: list[dict]
    sweep_records: list[dict]
    runtime_graph: Any
    intel_text: str
    #: Each alive Reasoner's target noun and habitat, from its receipt.
    readings: dict[int, str]
    alive_rids: set[int]
    finalized: dict[int, dict]
    #: Every alive Reasoner's ranked candidates as dicts: its latest
    #: ``record_evidence``, else its pre-flight ranking.
    candidates: dict[int, list[dict]]
    extensions_so_far: int


def judge_tour_end(
    state: Any,
    lock: Any,
    *,
    cfg: Any,
    endpoint: Any,
    world_xy: WorldXY,
    place: Callable[[object], "tuple[float, float] | None"],
    operator_intel: str,
    workdir: Path | str | None,
) -> dict[str, Any] | None:
    """One pass through the Judge; see ``SearchLoop.judge_tour_end`` for
    what it returns."""
    from worlds.search.reasoning.judge import (
        JudgeBlocks,
        run_judge,
    )
    from worlds.search.reasoning.neighbours_block import (
        build_runtime_neighbours_block,
    )

    with lock:
        if state.confirmed_target_xy is not None:
            state.judge_last_extension = None
            return {"terminal": "already_committed"}
        seen = _read_pass_inputs(state)

    max_extensions = int(getattr(cfg, "judge_max_extensions", 2))
    allow_extension = seen.extensions_so_far < max_extensions
    # What the Judge reads, less the verdicts and the neighbours, which the
    # no-evidence path leaves empty.
    blocks_with = partial(
        JudgeBlocks,
        operator_intel=operator_intel.strip() or seen.intel_text.strip(),
        reasoners_reading=seen.readings,
        alive_reasoner_candidates=seen.candidates,
        examiner_enabled=bool(cfg.examiner_enabled),
    )

    # No verdict, no sweep record and no ranking (pre-flight rankings
    # included): commit the lowest-rid Reasoner's pre-flight binding.
    no_runtime_evidence = (
        not seen.examiner_verdicts
        and not seen.sweep_records
        and not any(seen.candidates.values())
    )
    if no_runtime_evidence:
        return _commit_forced_preflight_choice(
            blocks=blocks_with(runtime_examiner_verdicts=[], neighbours_block=""),
            extension_idx=seen.extensions_so_far,
            preflight_alive_rids=seen.alive_rids,
            preflight_finalized=seen.finalized,
            state=state,
            lock=lock,
            world_xy=world_xy,
            workdir=workdir,
            reason="empty_archive_and_no_candidates",
        )

    neighbours_block = build_runtime_neighbours_block(
        _neighbour_candidates(seen, world_xy),
        seen.runtime_graph,
        world_xy_resolver=world_xy,
    )

    judge_blocks = blocks_with(
        runtime_examiner_verdicts=seen.examiner_verdicts,
        neighbours_block=neighbours_block,
    )
    decision = run_judge(
        blocks=judge_blocks,
        vllm_url=endpoint.vllm_url,
        api_key=endpoint.api_key,
        model=endpoint.model,
        allow_extension=allow_extension,
        extensions_so_far=seen.extensions_so_far,
        max_extensions=max_extensions,
    )
    if decision is None:
        log.warning("judge: no valid answer; routing to the constrained re-judge")
        reason = "judge_unanswered"
    elif decision["terminal"] == "submit_final_target":
        fid, xy, reason = _ground_the_answer(decision, world_xy)
    else:
        reason = None
    if reason is not None:
        return _commit_reasoned_constrained_choice(
            blocks=judge_blocks,
            extension_idx=seen.extensions_so_far,
            reasoner_candidates_snapshot=seen.candidates,
            preflight_alive_rids=seen.alive_rids,
            preflight_finalized=seen.finalized,
            state=state,
            lock=lock,
            endpoint=endpoint,
            world_xy=world_xy,
            workdir=workdir,
            reason=reason,
        )
    terminal = decision["terminal"]
    if terminal == "submit_final_target":
        _accept_commit(state, lock, decision, fid, xy, seen.extensions_so_far)
    else:
        _accept_extension(state, lock, decision, place, seen.extensions_so_far, max_extensions)

    stamp_commit_path(decision)
    if workdir is not None:
        write_judge_decision(
            workdir=workdir,
            decision=decision,
            extension_idx=seen.extensions_so_far,
            blocks=judge_blocks,
            candidate_world_xy=_candidate_world_xy(seen.candidates, world_xy),
        )
    if terminal == "request_second_pass" and not decision["viewpoints_to_revisit"]:
        log.warning(
            "judge: request_second_pass names no object the graph places; "
            "asking the forced pass"
        )
        return judge_tour_end(
            state,
            lock,
            cfg=cfg,
            endpoint=endpoint,
            world_xy=world_xy,
            place=place,
            operator_intel=operator_intel,
            workdir=workdir,
        )

    return decision


def _read_pass_inputs(state: Any) -> _PassInputs:
    """Everything one pass reads from the state. Caller holds the lock."""
    s = state
    runtime_examiner_verdicts = [
        dict(v)
        for v in (s._examiner_verdict_archive or [])
        if isinstance(v, dict)
    ]
    sweep_records = list(s.cross_pollinate_records or [])
    runtime_graph = s.runtime_graph
    last_intel_text = getattr(s, "last_intel_text", "") or ""
    last_noun = getattr(s, "last_target_noun", "") or ""
    preflight_alive_rids = set(s.reasoner_alive_rids or set())
    preflight_finalized = dict(s.reasoner_finalized or {})
    alive_rids = sorted(s.reasoner_alive_rids or set())
    reasoner_candidates_snapshot: dict[int, list[dict]] = {}
    for rid in alive_rids:
        cands = s.reasoner_candidates.get(int(rid)) or []
        if cands:
            reasoner_candidates_snapshot[int(rid)] = [
                candidate_belief_to_dict(c) for c in cands
            ]
        else:
            # No runtime record_evidence: fall back to the
            # reasoner agent's justified preflight ranking so
            # the judge still reasons over an agent
            # ranking rather than nothing for this reasoner.
            reasoner_candidates_snapshot[int(rid)] = (
                _preflight_candidates_to_dicts(
                    preflight_finalized.get(int(rid)), last_noun
                )
            )
    return _PassInputs(
        examiner_verdicts=runtime_examiner_verdicts,
        sweep_records=sweep_records,
        runtime_graph=runtime_graph,
        intel_text=last_intel_text,
        readings={
            int(rid): _reading((preflight_finalized.get(int(rid)) or {}).get("receipt"))
            for rid in alive_rids
        },
        alive_rids=preflight_alive_rids,
        finalized=preflight_finalized,
        candidates=reasoner_candidates_snapshot,
        extensions_so_far=int(s.judge_extension_count),
    )


def _reading(receipt: Any) -> str:
    """A receipt's target noun and habitat, as the Judge reads them."""
    receipt = receipt if isinstance(receipt, dict) else {}
    return "; ".join(
        part
        for part in (str(receipt.get(k) or "").strip() for k in ("target_noun", "target_habitat"))
        if part
    )


def _neighbour_candidates(
    seen: _PassInputs, world_xy: WorldXY
) -> list[tuple[str, tuple[float, float]]]:
    """The objects whose graph neighbourhood the Judge reads, with where
    each grounds.

    Every candidate a Reasoner ranks (every rank 0, then every rank 1, ...;
    the prompt bound trims from the end), then every object the Examiner
    named. Built the same way in both arms: without the Examiner its part
    is empty.
    """
    ranked = sorted(
        (int(c.get("rank") or 0), int(rid), str(c.get("target_fid") or "").strip())
        for rid, cands in seen.candidates.items()
        for c in cands or []
    )
    neighbour_fids = [fid for _rank, _rid, fid in ranked] + (
        runtime_examiner_candidate_fids(seen.examiner_verdicts)
    )
    candidates_for_neighbours: list[tuple[str, tuple[float, float]]] = []
    for fid in dict.fromkeys(f for f in neighbour_fids if f):
        xy = world_xy(fid)
        if xy is not None:
            candidates_for_neighbours.append((fid, (float(xy[0]), float(xy[1]))))
    return candidates_for_neighbours


def _ground_the_answer(
    decision: dict, world_xy: WorldXY
) -> tuple[str, tuple[float, float] | None, str | None]:
    """The Judge's ``submit_final_target``: its fid, where it grounds, and
    the reason it falls to the ladder (``None`` when it stands). A fid that
    grounds stands whether or not any Reasoner ranked it: the harness
    checks only that a target CAN ground."""
    fid = str(decision.get("target_fid") or "").strip()
    if not fid:
        log.warning(
            "judge: submit_final_target carried an empty fid; "
            "routing to the constrained re-judge"
        )
        return fid, None, "empty_target_fid"
    xy = world_xy(fid)
    if xy is None:
        # The Judge's fid is not in the graph: route to the reasoned
        # constrained commit over the groundable enum so descent still
        # gets a justified target.
        log.warning(
            "judge: submit_final_target fid=%s is valid but "
            "ungroundable; routing to reasoned constrained commit",
            fid,
        )
        return fid, None, "judge_target_fid_ungroundable"
    return fid, xy, None


def _record_commit(state: Any, lock: Any, fid: str, xy: tuple[float, float]) -> None:
    """Lock the commit onto the state: the snapshot reads it from here."""
    with lock:
        state.locked_detection_id = fid
        state.confirmed_target_xy = (float(xy[0]), float(xy[1]))
        state.lock_step = 0
        state.judge_last_extension = None


def _accept_commit(
    state: Any,
    lock: Any,
    decision: dict,
    fid: str,
    xy: tuple[float, float],
    extensions_used: int,
) -> None:
    """The Judge's own commit, whose fid grounds: lock it onto the state and
    say where it stands on the decision."""
    _record_commit(state, lock, fid, xy)
    decision["world_xy_resolved"] = list(xy)
    log.info(
        "judge: submit_final_target fid=%s extensions_used=%d "
        "world_xy=%s",
        fid,
        extensions_used,
        xy,
    )


def _accept_extension(
    state: Any,
    lock: Any,
    decision: dict,
    place: Callable[[object], "tuple[float, float] | None"],
    extensions_so_far: int,
    max_extensions: int,
) -> None:
    """A request for another pass: keep the objects the graph places, count
    one extension, and leave the request for the next pass's stop packets.

    A stop is appended over each object the runtime graph places
    (``feature_tour.apply_judge_extension`` reads that graph); a request
    that places none would fly nothing, so it spends every extension and
    the forced pass answers now.
    """
    with lock:
        nodes = state.runtime_graph.nodes
        placed = [
            vp
            for vp in decision.get("viewpoints_to_revisit") or []
            if isinstance(vp, dict)
            and (fid := str(vp.get("target_fid") or "").strip()) in nodes
            and place(nodes[fid].centroid) is not None
        ]
    decision["viewpoints_to_revisit"] = placed
    with lock:
        state.judge_extension_count = (
            extensions_so_far + 1 if placed else max_extensions
        )
        state.judge_last_extension = {
            "round": int(state.judge_extension_count),
            "reason": str(decision.get("reason") or ""),
            "viewpoints_to_revisit": placed,
        } if placed else None
    log.info(
        "judge: request_second_pass extensions_used=%d -> %d "
        "viewpoints=%d",
        extensions_so_far,
        state.judge_extension_count,
        len(placed),
    )


# ---------------------------------------------------------------------------
# The ladder below the Judge
# ---------------------------------------------------------------------------


def _commit_reasoned_constrained_choice(
    *,
    state: Any,
    lock: Any,
    blocks: Any,
    endpoint: Any,
    extension_idx: int,
    reasoner_candidates_snapshot: dict[int, list[dict]],
    preflight_alive_rids: set[int],
    preflight_finalized: dict[int, dict],
    world_xy: WorldXY,
    workdir: Path | str | None,
    reason: str,
) -> dict[str, Any] | None:
    """The ladder below the Judge, tier by tier, stamped ``<reason>:<tier>``.

    Reached when the Judge gives no valid answer (``judge_unanswered``),
    names an empty fid (``empty_target_fid``) or names one that does not
    ground (``judge_target_fid_ungroundable``). The tiers, in order:

      1. ``reasoned_constrained``: one :func:`run_judge` call over the
         SAME blocks with ``target_fid`` locked to the groundable
         candidates (:func:`_groundable_valid_fids`), so the model
         reasons over the agents' rankings and cannot re-emit an
         ungroundable fid. Skipped when nothing grounds.
      2. ``rank0_consensus``: :func:`judge.rank0_consensus`, if it
         grounds.
      3. ``rank0_then_groundwalk``: :func:`_ground_walk_snapshot`.
      4. ``preflight_binding`` / ``preflight_leaf``:
         :func:`_forced_preflight_choice`.

    Returns a ``submit_final_target``-shaped decision with
    ``confirmed_target_xy`` set, recorded as this Judge pass
    (:func:`write_judge_decision`), or ``None`` only in the
    catastrophic case where no alive reasoner carries any groundable
    target (the same case the no-runtime-evidence branch handles).
    """
    examiner_verdicts = getattr(blocks, "runtime_examiner_verdicts", [])
    chosen = _reasoned_constrained_tier(
        blocks, endpoint, reasoner_candidates_snapshot, examiner_verdicts, world_xy, reason
    )
    if chosen is None:
        chosen = _rank0_consensus_tier(blocks, world_xy, reason)
    if chosen is None:
        chosen = _ground_walk_tier(reasoner_candidates_snapshot, examiner_verdicts, world_xy, reason)
    if chosen is None:
        choice = _forced_preflight_choice(
            state, preflight_alive_rids, preflight_finalized, world_xy
        )
        if choice is None:
            log.warning(
                "judge: reasoned constrained commit (%s) found no "
                "groundable pre-flight target on any alive reasoner "
                "(no binding candidate and no grounded leaf referent); "
                "runner has no target",
                reason,
            )
            return None
        chosen_fid, tier = choice
        chosen = (
            chosen_fid,
            (
                "Last-resort grounder: no runtime candidate or archive "
                "anchor grounded; committed a pre-flight potential target "
                "(binding candidate or grounded leaf referent)."
            ),
            f"{reason}:{tier}",
        )
    chosen_fid, rationale, fallback_tag = chosen
    return _commit_fallback(
        state,
        lock,
        fid=chosen_fid,
        rationale=rationale or f"Reasoned cross-reasoner commit ({fallback_tag}).",
        fallback_tag=fallback_tag,
        world_xy=world_xy,
        workdir=workdir,
        extension_idx=extension_idx,
        blocks=blocks,
        candidate_world_xy=_candidate_world_xy(reasoner_candidates_snapshot, world_xy),
    )


def _commit_fallback(
    state: Any,
    lock: Any,
    *,
    fid: str,
    rationale: str,
    fallback_tag: str,
    world_xy: WorldXY,
    workdir: Path | str | None,
    extension_idx: int,
    blocks: Any,
    candidate_world_xy: dict[str, list[float] | None],
) -> dict[str, Any] | None:
    """Commit the fid a tier below the Judge chose: lock it onto the
    state, stamp the tier (``fallback_tag``) and record the pass
    (:func:`write_judge_decision`). ``None`` when the fid does not ground."""
    xy = world_xy(fid)
    if xy is None:
        log.warning(
            "judge: %s picked %s but it does not ground; runner has no target",
            fallback_tag,
            fid,
        )
        return None
    _record_commit(state, lock, fid, xy)
    decision = stamp_commit_path({
        "terminal": "submit_final_target",
        "target_fid": fid,
        "rationale": rationale,
        "fallback": fallback_tag,
        "world_xy_resolved": [float(xy[0]), float(xy[1])],
    })
    if workdir is not None:
        write_judge_decision(
            workdir=workdir,
            decision=decision,
            extension_idx=extension_idx,
            blocks=blocks,
            candidate_world_xy=candidate_world_xy,
        )
    log.info("judge: %s committed fid=%s xy=%s", fallback_tag, fid, xy)
    return decision


def _reasoned_constrained_tier(
    blocks: Any,
    endpoint: Any,
    reasoner_candidates_snapshot: dict[int, list[dict]],
    examiner_verdicts: list[dict],
    world_xy: WorldXY,
    reason: str,
) -> tuple[str, str, str] | None:
    """Tier 1: the Judge re-run over the same blocks with ``target_fid``
    closed to the candidates that ground. ``(fid, rationale, tag)``, or
    ``None`` when nothing grounds or the re-run names nothing in the enum."""
    from worlds.search.reasoning.judge import run_judge

    groundable = _groundable_valid_fids(
        reasoner_candidates_snapshot, examiner_verdicts, world_xy
    )
    if not groundable:
        return None
    rdec = run_judge(
        blocks=blocks,
        vllm_url=endpoint.vllm_url,
        api_key=endpoint.api_key,
        model=endpoint.model,
        allow_extension=False,
        extensions_so_far=0,
        max_extensions=0,
        forced_target_enum=groundable,
    ) or {}
    cand = str(rdec.get("target_fid") or "").strip()
    if cand not in set(groundable):
        return None
    return (
        cand,
        str(rdec.get("rationale") or "").strip(),
        f"{reason}:reasoned_constrained",
    )


def _rank0_consensus_tier(
    blocks: Any, world_xy: WorldXY, reason: str
) -> tuple[str, str, str] | None:
    """Tier 2: the object most Reasoners rank first, if it grounds."""
    from worlds.search.reasoning.judge import rank0_consensus

    cons_fid = rank0_consensus(blocks)
    if not cons_fid or world_xy(cons_fid) is None:
        return None
    return (
        cons_fid,
        (
            "Cross-reasoner rank-0 consensus: the candidate the most "
            "Reasoners rank first."
        ),
        f"{reason}:rank0_consensus",
    )


def _ground_walk_tier(
    reasoner_candidates_snapshot: dict[int, list[dict]],
    examiner_verdicts: list[dict],
    world_xy: WorldXY,
    reason: str,
) -> tuple[str, str, str] | None:
    """Tier 3: the first ranked candidate, rank 0 first, that grounds, then
    the first object the Examiner named that does."""
    gw = _ground_walk_snapshot(reasoner_candidates_snapshot, examiner_verdicts, world_xy)
    if gw is None:
        return None
    return (
        gw[0],
        (
            "Deterministic groundable rank-walk over the "
            "cross-reasoner ranked candidates (rank-0-first) "
            "after the reasoned commit and rank-0 consensus "
            "could not ground."
        ),
        f"{reason}:rank0_then_groundwalk",
    )


def _commit_forced_preflight_choice(
    *,
    state: Any,
    lock: Any,
    blocks: Any,
    extension_idx: int,
    preflight_alive_rids: set[int],
    preflight_finalized: dict[int, dict],
    world_xy: WorldXY,
    workdir: Path | str | None,
    reason: str,
) -> dict[str, Any] | None:
    """Degenerate fallback when the runtime archive yielded nothing.

    Picks a pre-flight potential target via
    :func:`_forced_preflight_choice` (a binding candidate, or the
    lowest-rid reasoner's first grounded leaf referent) and commits.
    Returns a dict in the same shape as ``submit_final_target`` so the
    runner can drive descent without special-casing, and records it as
    this Judge pass (:func:`write_judge_decision`). Returns ``None``
    only in the catastrophic case where no alive reasoner carries
    any groundable target.
    """
    choice = _forced_preflight_choice(
        state, preflight_alive_rids, preflight_finalized, world_xy
    )
    if choice is None:
        log.warning(
            "judge: degenerate fallback (%s) found no groundable "
            "pre-flight target on any alive reasoner (no binding "
            "candidate and no grounded leaf referent); runner has no "
            "target",
            reason,
        )
        return None
    fid, tier = choice
    fallback_tag = f"{reason}:{tier}"
    return _commit_fallback(
        state,
        lock,
        fid=fid,
        rationale=(
            f"Degenerate fallback ({fallback_tag}). Committed the lowest "
            "alive-reasoner-id pre-flight potential target that grounds."
        ),
        fallback_tag=fallback_tag,
        world_xy=world_xy,
        workdir=workdir,
        extension_idx=extension_idx,
        blocks=blocks,
        candidate_world_xy={},
    )


def _forced_preflight_choice(
    state: Any,
    preflight_alive_rids: set[int],
    preflight_finalized: dict[int, dict],
    world_xy: WorldXY,
) -> tuple[str, str] | None:
    """Pick a fid from pre-flight commitments alone, and name the tier.

    The deterministic fallback when the runtime archive has no
    committable target. Returns ``(fid, tier)``, or ``None`` only
    when no alive reasoner carries any groundable target
    at all (a catastrophic compile state, not the no-SAM-detection
    case).

    ``preflight_binding`` walks alive reasoner ids ascending and
    returns the first binding candidate (the agents' ranked best
    first) whose fid grounds, walking the target binding first (the
    one the Judge reads the Reasoner's pre-flight ranking from,
    :func:`_target_binding`) and the anchors' bindings after it.
    ``preflight_leaf`` is the guarantee:
    every alive reasoner is alive because its question forest carries
    at least one grounded leaf ``referent_fid`` (a potential target the
    broken filter kept it for), so when no binding candidate grounds
    we commit the lowest-rid reasoner's first groundable leaf
    referent.
    """
    ordered = sorted(int(rid) for rid in preflight_alive_rids)
    target_noun = getattr(state, "last_target_noun", "") or ""
    for rid in ordered:
        finalized = preflight_finalized.get(int(rid))
        if not isinstance(finalized, dict):
            continue
        receipt = finalized.get("tour_plan_receipt") or finalized.get("receipt") or {}
        if not isinstance(receipt, dict):
            continue
        bindings = list(receipt.get("bindings") or receipt.get("resolved_bindings") or [])
        target = _target_binding(bindings, target_noun)
        if target is not None:
            bindings = [target] + [b for b in bindings if b is not target]
        for binding in bindings:
            if not isinstance(binding, dict):
                continue
            for cand in binding.get("candidates") or []:
                if not isinstance(cand, dict):
                    continue
                fid = str(cand.get("feature_id") or "").strip()
                if fid and world_xy(fid) is not None:
                    return fid, "preflight_binding"
    leaf = _first_groundable_leaf_referent(state, ordered, world_xy)
    return (leaf, "preflight_leaf") if leaf is not None else None


def _first_groundable_leaf_referent(
    state: Any, ordered_rids: list[int], world_xy: WorldXY
) -> str | None:
    """Lowest-rid alive reasoner's first groundable leaf referent.

    Walks each alive reasoner's question forest in id order and
    returns the first leaf ``referent_fid`` ``world_xy`` can ground. This is the pre-flight potential target
    every alive reasoner is guaranteed to carry, so it is the never-None
    backstop for the commit floor.
    """
    questions = getattr(state, "reasoner_questions", None) or {}
    for rid in ordered_rids:
        for node in questions.get(int(rid)) or []:
            if not isinstance(node, dict) or node.get("kind") != "leaf":
                continue
            fid = str(node.get("referent_fid") or "").strip()
            if fid and world_xy(fid) is not None:
                return fid
    return None


def _groundable_valid_fids(
    reasoner_candidates_snapshot: dict[int, list[dict]],
    runtime_examiner_verdicts: list[dict] | None,
    world_xy: WorldXY,
) -> list[str]:
    """Sorted, deduped fids the runtime graph can ground.

    The closed universe the reasoned constrained commit may pick
    from: every alive reasoner's ranked candidate ``target_fid`` (its
    latest ``record_evidence``, else its pre-flight ranking) plus every
    candidate named by the runtime examiner, filtered to those
    ``world_xy`` resolves.
    """
    out: set[str] = set()
    for cands in reasoner_candidates_snapshot.values():
        for c in cands or []:
            if not isinstance(c, dict):
                continue
            fid = str(c.get("target_fid") or "").strip()
            if fid and fid not in out and world_xy(fid) is not None:
                out.add(fid)
    for fid in runtime_examiner_candidate_fids(
        runtime_examiner_verdicts or []
    ):
        if fid and fid not in out and world_xy(fid) is not None:
            out.add(fid)
    return sorted(out)


def runtime_examiner_candidate_fids(records: list[dict]) -> list[str]:
    """Candidate fids named by the runtime examiner archive."""
    out: list[str] = []
    seen: set[str] = set()
    for rec in records or []:
        if not isinstance(rec, dict):
            continue
        for key in ("satisfying_fid", "candidate_fid", "target_fid", "memory_key"):
            fid = str(rec.get(key) or "").strip()
            if not fid or fid in seen:
                continue
            seen.add(fid)
            out.append(fid)
    return out


def _ground_walk_snapshot(
    reasoner_candidates_snapshot: dict[int, list[dict]],
    runtime_examiner_verdicts: list[dict] | None,
    world_xy: WorldXY,
) -> tuple[str, tuple[float, float]] | None:
    """Deterministic groundable pick: rank-0-across-reasoners first.

    Walks the cross-reasoner ranked snapshot by ascending rank
    (every reasoner's rank 0, then every rank 1, ...), tie-broken
    by ascending rid then lexicographic fid, returning the first
    fid the runtime graph grounds. Falls to a scan of runtime
    examiner fids when no snapshot candidate grounds. Mirrors the
    :func:`judge.rank0_consensus` tie discipline; introduces no
    numeric weights.
    """
    by_rank: dict[int, list[tuple[int, str]]] = {}
    for rid in sorted(reasoner_candidates_snapshot):
        for c in reasoner_candidates_snapshot[rid] or []:
            if not isinstance(c, dict):
                continue
            fid = str(c.get("target_fid") or "").strip()
            if not fid:
                continue
            rank = int(c.get("rank") or 0)
            by_rank.setdefault(rank, []).append((int(rid), fid))
    for rank in sorted(by_rank):
        for _rid, fid in sorted(by_rank[rank], key=lambda t: (t[0], t[1])):
            xy = world_xy(fid)
            if xy is not None:
                return fid, (float(xy[0]), float(xy[1]))
    for fid in runtime_examiner_candidate_fids(
        runtime_examiner_verdicts or []
    ):
        xy = world_xy(fid)
        if xy is not None:
            return fid, (float(xy[0]), float(xy[1]))
    return None


# ---------------------------------------------------------------------------
# What the Judge reads of a Reasoner with no runtime ranking, and the record
# ---------------------------------------------------------------------------


def _preflight_candidates_to_dicts(finalized: Any, target_noun: str) -> list[dict]:
    """Project a reasoner's preflight receipt target binding into the
    judge candidate-dict shape.

    Used as the fallback for an alive reasoner that committed no
    runtime ``record_evidence`` (carry_on only). The reasoner agent
    still produced a justified ranking at resolution time; surfacing it
    lets the judge reason over that agent ranking instead of
    seeing nothing for the reasoner. ``rank`` mirrors the receipt
    list order (index 0 = the agent's best); ``prose_belief`` carries
    the per-candidate resolution ``reason``; ``source`` marks the
    block as preflight so the judge prompt labels it.
    """
    if not isinstance(finalized, dict):
        return []
    receipt = finalized.get("tour_plan_receipt") or finalized.get("receipt") or {}
    if not isinstance(receipt, dict):
        return []
    bindings = receipt.get("bindings") or receipt.get("resolved_bindings") or []
    if not isinstance(bindings, list):
        return []
    chosen = _target_binding(bindings, target_noun)
    if chosen is None:
        return []
    binding_reason = str(chosen.get("reason") or "").strip()
    out: list[dict] = []
    for rank, c in enumerate(chosen.get("candidates") or []):
        if not isinstance(c, dict):
            continue
        fid = c.get("feature_id")
        if not isinstance(fid, str) or not fid.strip():
            continue
        cand_reason = str(c.get("reason") or "").strip()
        out.append(
            {
                "target_fid": fid.strip(),
                "rank": rank,
                "prose_belief": cand_reason or binding_reason,
                "question_verdicts": [],
                "co_equal_with_prev": bool(c.get("co_equal_with_prev", False)),
                "source": "preflight_resolution",
            }
        )
    return out


def _target_binding(bindings: list, target_noun: str) -> dict | None:
    """The receipt binding that names the target: the resolved one named
    ``target_noun``, else the first resolved one, else the first that
    carries candidates at all."""
    want = (target_noun or "").strip().casefold()
    chosen: dict | None = None
    fallback_any: dict | None = None
    for b in bindings:
        if not isinstance(b, dict):
            continue
        cands = b.get("candidates")
        if not isinstance(cands, list) or not cands:
            continue
        # Remember the first binding that carries candidates regardless of
        # status, so a reasoner whose bindings never got marked
        # "resolved" still surfaces its pre-flight potential targets to
        # the judge and the commit floor.
        if fallback_any is None:
            fallback_any = b
        if b.get("status") != "resolved":
            continue
        name = str(b.get("name") or "").strip().casefold()
        if want and name == want:
            chosen = b
            break
        if chosen is None:
            chosen = b
    if chosen is None:
        chosen = fallback_any
    return chosen


def _candidate_world_xy(
    reasoner_candidates_snapshot: dict[int, list[dict]], world_xy: WorldXY
) -> dict[str, list[float] | None]:
    """Where each ranked candidate grounds, ``None`` for one that does
    not: a detection exists only in this episode's runtime graph, so the
    audit records its place for every reader after the episode."""
    out: dict[str, list[float] | None] = {}
    for cands in reasoner_candidates_snapshot.values():
        for c in cands or []:
            fid = str(c.get("target_fid") or "").strip()
            if fid and fid not in out:
                xy = world_xy(fid)
                out[fid] = [float(xy[0]), float(xy[1])] if xy is not None else None
    return out


def write_judge_decision(
    *,
    workdir: Path | str,
    decision: dict[str, Any],
    extension_idx: int,
    blocks: Any,
    candidate_world_xy: dict[str, list[float] | None],
) -> None:
    """Persist one pass through the Judge, whichever tier answered it.

    Every tier writes this one record: the decision with ``commit_path``
    stamped on it (``fallback`` verbatim, else ``judge``), the blocks
    the pass read, and ``candidate_world_xy`` placing every ranked
    candidate. It lands as ``<workdir>/flight/judge/extension_<n>.json``,
    one per pass, and, when the pass commits, as
    ``<workdir>/flight/commit_decision.json``, so a reader can attribute
    every commitment to its tier and replay every pass. A second-pass
    request never reaches the commit file, whatever candidate it names.
    A write the host cannot make raises (``errors.is_infra_fault``).
    """
    stamp_commit_path(decision)
    wd_path = Path(workdir)
    audit_dir = wd_path / "flight" / "judge"
    audit_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "extension_idx": int(extension_idx),
        "operator_intel": blocks.operator_intel,
        "reasoners_reading": {
            str(rid): reading for rid, reading in blocks.reasoners_reading.items()
        },
        "neighbours_block": blocks.neighbours_block,
        "alive_reasoner_candidates": {
            str(rid): cands
            for rid, cands in blocks.alive_reasoner_candidates.items()
        },
        "runtime_examiner_verdicts": list(
            getattr(blocks, "runtime_examiner_verdicts", [])
        ),
        "candidate_world_xy": candidate_world_xy,
        "decision": decision,
    }
    write_commit_decision(audit_dir / f"extension_{extension_idx:02d}.json", payload)
    if is_commit(decision):
        write_commit_decision(commit_decision_path(wd_path), payload)
