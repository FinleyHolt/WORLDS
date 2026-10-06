"""The grading at a stop: the Examiner's verdicts and the graph's checks.

Algorithm 1 line 9, "Examiner grades each observed object", and §III-C,
Execution and verification. Every hypothesis is judged against the same
observation by the same standard, so the grading belongs to one Examiner,
not to the Reasoners. For each observation the stop carries (one object and
the questions the Reasoners asked of it), :func:`examine_stop` makes one
Examiner call that answers every question PASS, FAIL or UNKNOWN on the
stop's marked views (``examiner_marks.py``), with the instruction, the
object's graph context and the Examiner's memory of earlier stops. The calls
run concurrently; their verdicts fold into that memory and into the archive
the Judge reads, in observation order.

Beside the Examiner, :func:`sweep_stop` runs the graph's deterministic
checks (§III-B, Spatial relations: "the same geometry supplies the
deterministic checks that accompany the Examiner's visual verdicts"): every
alive Reasoner's spatial and class questions are answered from the runtime
graph's centroids and the stop's segmented labels, LLM-free, by
``reasoning/cross_pollinate.py``. The checks run in every arm; the
no-Examiner arm skips :func:`examine_stop` (``SearchLoop.advance_at_stop_prep``).

Both watch the stop round's ``cancel_event``: a round that closes first
folds nothing.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

log = logging.getLogger(__name__)


def examine_stop(
    state: Any,
    lock: Any,
    *,
    cfg: Any,
    endpoint: Any,
    world_xy: Callable[[str], tuple[float, float] | None],
    marked_views: Callable[..., list[tuple[str, bytes]]],
    tool_ctx: Callable[[], Any],
    stop_id: str,
    observations: list[dict],
    operator_intel: str,
    frame_idx: int,
    step_idx: int,
    cancel_event: threading.Event,
) -> list[dict]:
    """One Examiner call per observation at this stop; the verdicts.

    ``observations`` is the list of ``Observation`` dicts (in tour.json
    shape) the executor wants answered at this pose. Each observation =
    ``(target_fid | target_pose, questions[], priority, ...)``. The examiner
    answers each observation separately so memory can track per-target
    predicate state, and a multi-target waypoint (e.g. a pose covering
    buildings A + B) produces one verdict per target.

    ``world_xy``, ``marked_views`` and ``tool_ctx`` are the loop's, called
    with ``lock`` held; ``endpoint`` carries the serve's URL, key and model.
    Returns a list of per-observation verdict dicts, folded into the
    examiner memory and the verdict archive. Every call watches
    ``cancel_event``, the stop's round: when the round closes first, the
    calls are aborted and nothing is folded or returned.
    """
    from worlds.search.reasoning.examiner_agent import score_one_candidate_vlm

    with lock:
        s = state
        if s._examiner_memory is None:
            from worlds.search.reasoning.examiner_agent import (
                ExaminerMemory,
            )

            s._examiner_memory = ExaminerMemory()
        memory = s._examiner_memory

    # Build a global leaf index across all reasoner forests so
    # observation.question_ids can be resolved to leaf text /
    # referent / axis. Ids are reasoner-prefixed so there are
    # no collisions across reasoners.
    with lock:
        leaf_index = _leaf_index(state.reasoner_questions)

    jobs: list[dict] = []
    for obs_idx, obs in enumerate(observations):
        job = _examiner_job(
            state,
            lock,
            obs_idx=obs_idx,
            obs=obs,
            leaf_index=leaf_index,
            memory=memory,
            world_xy=world_xy,
            marked_views=marked_views,
            tool_ctx=tool_ctx,
            operator_intel=operator_intel,
            stop_id=stop_id,
            frame_idx=frame_idx,
        )
        if job is not None:
            jobs.append(job)

    def _run(job: dict) -> dict:
        return _run_examiner_job(
            job,
            score=score_one_candidate_vlm,
            endpoint=endpoint,
            timeout_s=float(cfg.examiner_timeout_s),
            cancel_event=cancel_event,
            stop_id=stop_id,
            frame_idx=frame_idx,
            step_idx=step_idx,
        )

    max_workers = max(1, int(getattr(cfg, "runtime_examiner_max_concurrent", 1)))
    results_by_obs_idx = _dispatch(jobs, _run, max_workers=max_workers, stop_id=stop_id)

    with lock:
        if cancel_event.is_set():
            # The round closed while the Examiner was out: its verdicts
            # go with it.
            return []
        return _fold_verdicts(state, memory, results_by_obs_idx, step_idx=step_idx)


def _dispatch(
    jobs: list[dict],
    run: Callable[[dict], dict],
    *,
    max_workers: int,
    stop_id: str,
) -> dict[int, dict]:
    """Run every job, concurrently when there are several and the config
    allows; the results keyed by observation index. Each observation has an
    independent Examiner transcript."""
    results_by_obs_idx: dict[int, dict] = {}
    if len(jobs) > 1 and max_workers > 1:
        worker_count = min(max_workers, len(jobs))
        log.info(
            "examiner fanout stop=%s observations=%d workers=%d",
            stop_id,
            len(jobs),
            worker_count,
        )
        with ThreadPoolExecutor(
            max_workers=worker_count,
            thread_name_prefix="runtime-examiner",
        ) as pool:
            future_to_idx = {
                pool.submit(run, job): int(job["obs_idx"])
                for job in jobs
            }
            for fut in as_completed(future_to_idx):
                results_by_obs_idx[future_to_idx[fut]] = fut.result()
    else:
        for job in jobs:
            results_by_obs_idx[int(job["obs_idx"])] = run(job)
    return results_by_obs_idx


def _fold_verdicts(
    state: Any, memory: Any, results_by_obs_idx: dict[int, dict], *, step_idx: int
) -> list[dict]:
    """Fold each verdict into the Examiner's memory and the Judge's archive,
    in observation order; the verdict records. Caller holds the lock."""
    verdicts: list[dict] = []
    for obs_idx in sorted(results_by_obs_idx):
        result = results_by_obs_idx[obs_idx]
        verdict_record = dict(result["record"])
        # Fold the verdict into the per-candidate cache so the
        # next stop's examiner prompt can read the cross-stop
        # predicate history. The serializable archive is what
        # tour-end judgment reads. Parallel examiner calls
        # use the same stop-start memory snapshot; updates are
        # applied here in observation order for deterministic
        # archive/memory state.
        memory.update_from_verdict(
            result["verdict"],
            required_predicates=list(result["questions"]),
            step_idx=step_idx,
        )
        state._examiner_verdict_archive.append(dict(verdict_record))
        verdicts.append(verdict_record)
    return verdicts


def _leaf_index(reasoner_questions: dict | None) -> dict[str, dict]:
    """Every Reasoner's leaf questions by id."""
    leaf_index: dict[str, dict] = {}
    for nodes in (reasoner_questions or {}).values():
        for node in nodes or []:
            if not isinstance(node, dict):
                continue
            if node.get("kind") != "leaf":
                continue
            nid = (node.get("id") or "").strip()
            if nid:
                leaf_index[nid] = node
    return leaf_index


def _memory_key(target_fid: Any, target_pose: Any) -> str:
    """Key for the examiner memory: the target_fid when set, otherwise a
    deterministic pose-derived key (so multiple arrivals at the same area
    aggregate the same way)."""
    if target_fid:
        return str(target_fid)
    if isinstance(target_pose, (list, tuple)) and len(target_pose) == 2:
        try:
            return (
                f"pose::{int(round(float(target_pose[0])))}::"
                f"{int(round(float(target_pose[1])))}"
            )
        except (TypeError, ValueError):
            return "free_look"
    return "free_look"


def _examiner_job(
    state: Any,
    lock: Any,
    *,
    obs_idx: int,
    obs: Any,
    leaf_index: dict[str, dict],
    memory: Any,
    world_xy: Callable[[str], tuple[float, float] | None],
    marked_views: Callable[..., list[tuple[str, bytes]]],
    tool_ctx: Callable[[], Any],
    operator_intel: str,
    stop_id: str,
    frame_idx: int,
) -> dict | None:
    """One observation's Examiner call, ready to run: its resolved
    questions, memory key and bundle (anchor context, cached verdicts,
    marked views), or ``None`` when it asks no question the forests hold
    and is not a Judge's look (``judge_asked``)."""
    from worlds.search.reasoning.examiner_agent import ExaminerBundle

    if not isinstance(obs, dict):
        return None
    target_fid = obs.get("target_fid")
    target_pose = obs.get("target_pose")
    question_ids = [
        qid
        for qid in (obs.get("question_ids") or [])
        if isinstance(qid, str) and qid in leaf_index
    ]
    resolved_leaves = [leaf_index[qid] for qid in question_ids]
    # One predicate per distinct question: Reasoners asking the same
    # thing of the same object ask it once.
    questions = list(dict.fromkeys(
        q
        for q in (
            str(leaf.get("text") or leaf.get("question_text") or "").strip()
            for leaf in resolved_leaves
        )
        if q
    ))
    if not questions and "judge_asked" in obs:
        # A stop the Judge appended over an object no Reasoner asked
        # about (``feature_tour.apply_judge_extension``): its predicates
        # are the Judge's reason for the look and the operator's words.
        questions = list(dict.fromkeys(
            q for q in (str(obs.get("judge_asked") or "").strip(), operator_intel.strip()) if q
        ))
        question_ids = [q for q in obs.get("question_ids") or [] if isinstance(q, str)]
    if not questions:
        return None
    key = _memory_key(target_fid, target_pose)

    # Anchor context from the graph: the object's class, its name
    # when it has one, and where it stands in the world frame.
    anchor_summary = ""
    crops: list[tuple[str, bytes]] = []
    with lock:
        node = state.runtime_graph.nodes.get(target_fid) if target_fid else None
        xy = world_xy(target_fid) if node is not None else None
        if node is not None and xy is not None:
            named = f", name={node.name!r}" if node.name else ""
            anchor_summary = (
                f"class={node.class_name}{named}, "
                f"world_xy=({xy[0]:.1f}, {xy[1]:.1f})"
            )
        cache_view = memory.cache_view(key)
        if target_fid:
            crops = marked_views(
                target_fid=target_fid,
                frame_idx=int(frame_idx),
            )

    bundle = ExaminerBundle(
        operator_intel=operator_intel,
        candidate_fid=key,
        candidate_anchor_summary=anchor_summary,
        # Observation questions ARE the predicates the examiner
        # must answer. All questions in an observation are
        # treated as required (the reasoner opted to ask them).
        required_predicates=list(questions),
        cache_view=cache_view,
        frame_idx=int(frame_idx),
        stop_id=stop_id,
        crops=crops,
    )

    with lock:
        ctx = tool_ctx()

    return {
        "obs_idx": int(obs_idx),
        "target_fid": target_fid,
        "target_pose": target_pose,
        "question_ids": list(question_ids),
        "resolved_leaves": [dict(leaf) for leaf in resolved_leaves],
        "questions": list(questions),
        "key": key,
        "bundle": bundle,
        "ctx": ctx,
    }


def _run_examiner_job(
    job: dict,
    *,
    score: Callable[..., Any],
    endpoint: Any,
    timeout_s: float,
    cancel_event: threading.Event,
    stop_id: str,
    frame_idx: int,
    step_idx: int,
) -> dict:
    """Run one observation's Examiner call; its verdict and the record the
    archive keeps. A call the stop's round cancels answers UNKNOWN to every
    question, and the caller discards it."""
    from worlds.llm.http import CallCancelled
    from worlds.search.reasoning.examiner_agent import ExaminerVerdict

    bundle = job["bundle"]
    questions = list(job["questions"])
    try:
        # Single dispatch through the VL examiner. It
        # auto-falls-back to the text-only path internally when
        # ``bundle.crops`` is empty (prebake fids or
        # staleness-gated frames). One prompt surface, one
        # schema, one tune.
        verdict = score(
            bundle=bundle,
            ctx=job["ctx"],
            model=endpoint.model,
            vllm_url=endpoint.vllm_url,
            api_key=endpoint.api_key,
            timeout=timeout_s,
            cancel_event=cancel_event,
        )
    except CallCancelled as exc:
        # The stop's round closed: the verdict is discarded below.
        verdict = ExaminerVerdict(
            candidate_fid=str(job["key"]),
            predicates_passed=[],
            predicates_failed=[],
            predicates_unknown=list(questions),
            confidence=0.0,
            reasoning=f"(cancelled: {exc})",
            raw={"fallback": "cancelled"},
            n_tool_turns=0,
        )

    verdict_record = {
        "stop_id": stop_id,
        "frame_idx": int(frame_idx),
        "step_idx": int(step_idx),
        "candidate_fid": job["key"],
        "target_fid": job["target_fid"],
        "target_pose": job["target_pose"],
        "questions": list(questions),
        "question_ids": list(job["question_ids"]),
        "resolved_leaves": list(job["resolved_leaves"]),
        "memory_key": job["key"],
        "predicates_passed": list(verdict.predicates_passed),
        "predicates_failed": list(verdict.predicates_failed),
        "predicates_unknown": list(verdict.predicates_unknown),
        "confidence": float(verdict.confidence),
        "satisfying_fid": verdict.satisfying_fid,
        "reasoning": verdict.reasoning,
        "n_tool_turns": int(verdict.n_tool_turns or 0),
        "n_crops": int(len(bundle.crops)),
    }
    return {
        "obs_idx": int(job["obs_idx"]),
        "questions": questions,
        "verdict": verdict,
        "record": verdict_record,
    }


def sweep_stop(
    state: Any,
    lock: Any,
    *,
    stop_id: str,
    frame_idx: int,
    cancel_event: threading.Event,
    world_xy: Callable[[str], tuple[float, float] | None],
) -> int:
    """Walk every alive reasoner's atomic question pairs against the
    runtime graph and append sweep records to
    ``_State.cross_pollinate_records``, unless the stop's round
    (``cancel_event``) closed first.

    Returns the number of records appended. The sweep is LLM-free;
    matching rules live in :mod:`worlds.search.reasoning.cross_pollinate`.
    A record re-deriving a finding the archive already holds for the
    same candidate and question (the same geometry at a later stop)
    is not appended again. ``world_xy`` takes ``lock`` itself.
    """
    from worlds.search.reasoning.cross_pollinate import (
        classes_covering_objects,
        cross_pollinate_evidence,
    )

    with lock:
        s = state
        runtime_graph = s.runtime_graph
        alive_rids = sorted(s.reasoner_alive_rids)
        obs_by_rid = {
            rid: list(s.reasoner_observations.get(rid) or []) for rid in alive_rids
        }
        questions_by_rid = {
            rid: [
                dict(n)
                for n in (s.reasoner_questions.get(rid) or [])
                if isinstance(n, dict)
            ]
            for rid in alive_rids
        }
        # The labels this stop's segmented objects were segmented under.
        record = s.perception_by_step.get(int(frame_idx))
        labels_by_detection = {
            fid: str(entry.get("label") or "")
            for fid, entry in (record.masks if record is not None else {}).items()
        }

    active_leaves, candidate_fids, asked_by = _active_leaves(
        alive_rids, obs_by_rid, questions_by_rid
    )
    if not active_leaves or not candidate_fids:
        return 0

    with lock:
        # Which labels cover each graph object at this stop: the
        # reasoner's authored ``expected_sam_classes`` intersects
        # against this map by exact set-membership.
        classes_covering = classes_covering_objects(runtime_graph, labels_by_detection)

    records = cross_pollinate_evidence(
        stop_id=stop_id,
        frame_idx=frame_idx,
        active_leaf_questions=active_leaves,
        candidate_fids=candidate_fids,
        asked_by=asked_by,
        world_xy_of=world_xy,
        classes_covering=classes_covering,
    )
    with lock:
        if cancel_event.is_set():
            return 0
        held = {
            (r.get("candidate_fid"), r.get("question_id"), r.get("evidence_summary"))
            for r in state.cross_pollinate_records
        }
        fresh = [
            r
            for r in records
            if (r["candidate_fid"], r["question_id"], r["evidence_summary"]) not in held
        ]
        state.cross_pollinate_records.extend(fresh)
    return len(fresh)


def _active_leaves(
    alive_rids: list[int],
    obs_by_rid: dict[int, list],
    questions_by_rid: dict[int, list[dict]],
) -> tuple[list[dict], list[str], dict[str, set[str]]]:
    """Every leaf question an alive Reasoner's observations ask, once; the
    candidate fids, the union of every observation's target_fid; and, per
    leaf id, the target fids whose observations ask it."""
    seen_leaf_ids: set[str] = set()
    active_leaves: list[dict] = []
    candidate_fids_set: set[str] = set()
    asked_by: dict[str, set[str]] = {}
    for rid in alive_rids:
        leaf_index = {
            n["id"]: n
            for n in questions_by_rid.get(rid, [])
            if isinstance(n, dict)
            and n.get("kind") == "leaf"
            and isinstance(n.get("id"), str)
        }
        for obs in obs_by_rid.get(rid, []):
            if not isinstance(obs, dict):
                continue
            fid = obs.get("target_fid")
            if isinstance(fid, str) and fid:
                candidate_fids_set.add(fid)
            for qid in obs.get("question_ids") or []:
                if not isinstance(qid, str):
                    continue
                leaf = leaf_index.get(qid)
                if leaf is None:
                    continue
                if isinstance(fid, str) and fid:
                    asked_by.setdefault(qid, set()).add(fid)
                if qid in seen_leaf_ids:
                    continue
                seen_leaf_ids.add(qid)
                active_leaves.append(leaf)
    return active_leaves, sorted(candidate_fids_set), asked_by
