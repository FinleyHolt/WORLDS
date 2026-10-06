"""Each Reasoner's round at a stop, and the stop's records.

Algorithm 1 line 10, "Reasoners update evidence and rankings", and §III-C,
Execution and verification: "Each Reasoner then updates its leading
candidate, alternatives, and supporting evidence, treating the verdicts as
weighted evidence rather than as decisions."

A stop is graded in three calls on ``SearchLoop``. The prep runs once per
stop, in tour order: the Examiner and the graph's checks
(``examination.py``), then :func:`pair_with_verdicts` pairs every
observation with its verdict into the immutable ``StopPrep`` every round
reads. :func:`reasoner_round` then runs one Reasoner's round, concurrently
across Reasoners: the stop packet (the observations and their verdicts under
the Reasoner's own questions, the graph's checks as the prep left them, the
objects segmented at this stop from :func:`detections_in_view`, the Judge's
last request for another pass), then the Reasoner's persistent conversation
answers it with ``record_evidence`` (a new ranking) or ``carry_on``. A round
the stop's deadline closes first is taken back whole. Last,
:func:`finalize_stop` folds the rankings into the state the Judge reads,
releases the stop's frame and writes the stop's records:
``compile/turn_<NNNN>/stop_<NNN>/`` (the round and each reply with its
packet) and ``flight/turns/turn_<NNNN>/r<i>/evidence.json`` (each
Reasoner's ranking as it stands).
"""

from __future__ import annotations

import json
import logging
import math
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from worlds.perception.viz.color import colour_reading
from worlds.search.loop_state import StopPrep
from worlds.sws.spatial import COMPASS_8, compass_bearing_deg

log = logging.getLogger(__name__)


def pair_with_verdicts(observations: list[dict], verdicts: list[dict]) -> list[dict]:
    """Pair observations with their verdicts in input order.

    The Examiner answers an observation only when it asks a question it can
    resolve (``examination._examiner_job``), and returns the verdicts in
    observation order, each naming the target and the question ids it
    graded. A verdict is paired with the observation it names; an
    observation that produced no verdict (it asked nothing, or nothing the
    question forests hold) is paired with an empty one, so the packet still
    lists it and its neighbour's verdict never slides onto it.
    """
    pending = list(verdicts)
    observations_with_verdicts: list[dict] = []
    for obs in observations:
        if not isinstance(obs, dict):
            continue
        verdict: dict = {}
        if pending and _answers(pending[0], obs):
            verdict = pending.pop(0)
        observations_with_verdicts.append({"observation": dict(obs), "verdict": verdict})
    return observations_with_verdicts


def _answers(verdict: dict, obs: dict) -> bool:
    """Whether ``verdict`` is the Examiner's on ``obs``: the same target, and
    question ids the observation asked."""
    asked = {
        qid
        for qid in (obs.get("question_ids") or [])
        if isinstance(qid, str) and qid.strip()
    }
    return (
        bool(asked)
        and isinstance(verdict, dict)
        and verdict.get("target_fid") == obs.get("target_fid")
        and set(verdict.get("question_ids") or []) <= asked
    )


def detections_in_view(
    state: Any,
    *,
    frame_idx: int,
    pose_xy: tuple[float, float],
    world_xy: Callable[[str], tuple[float, float] | None],
    limit: int = 40,
) -> list[dict[str, Any]]:
    """The runtime objects segmented at this stop, as rows for the packet.

    One row per mask the stop's perception produced: label, colour votes,
    confidence, position, range and bearing from the stop, and where it
    stands from the nearest prior ("8 m north of parking_0"). Highest
    confidence first. Runs with the loop's lock held.
    """
    s = state
    rg = getattr(s, "runtime_graph", None)
    nodes = getattr(rg, "nodes", None) or {}
    rows: list[dict[str, Any]] = []
    record = s.perception_by_step.get(int(frame_idx))
    for fid in list(record.masks if record is not None else {}):
        node = nodes.get(fid)
        if node is None:
            continue
        xy = world_xy(fid)
        if xy is None:
            continue
        tags = getattr(node, "tags", None) or {}
        votes = (getattr(node, "semantic_attributes", None) or {}).get("color") or {}
        dx, dy = xy[0] - pose_xy[0], xy[1] - pose_xy[1]
        ground = ""
        for nb in rg.proximity(fid, 25.0, top_k=8):
            other = nodes.get(nb.get("neighbor_id"))
            if other is not None and getattr(other, "provenance", "prebaked") == "prebaked":
                # ``proximity`` gives the prior's direction from the object;
                # the row says the object's from the prior.
                back = COMPASS_8[(COMPASS_8.index(nb["direction"]) + 4) % 8]
                ground = (
                    f"{float(nb.get('distance_m') or 0.0):.0f} m {back} of {nb['neighbor_id']}"
                )
                break
        rows.append(
            {
                "fid": fid,
                "label": str(
                    getattr(node, "name", None) or tags.get("label") or getattr(node, "class_name", "?")
                ),
                "colour": colour_reading(votes),
                "confidence": float(getattr(node, "confidence", 0.0) or 0.0),
                "world_xy": (round(float(xy[0]), 1), round(float(xy[1]), 1)),
                "distance_m": round(math.hypot(dx, dy), 1),
                # The graph's compass, as ``proximity`` reads ``ground``.
                "bearing_deg": round(compass_bearing_deg(dy, dx)),
                "ground": ground,
            }
        )
    rows.sort(key=lambda r: (-r["confidence"], r["fid"]))
    return rows[:limit]


def _evidence_fid(fid: object) -> str | None:
    """``fid`` as a graph object a verdict or check names, or ``None`` for
    nothing."""
    if not isinstance(fid, str):
        return None
    return fid.strip() or None


def receipt_bindings(finalized: Any) -> list[dict]:
    """A Reasoner's tour-plan receipt bindings (``ask.combine_split_bindings``):
    each resolved one with its candidates, best first; ``[]`` for a
    Reasoner with no plan."""
    if not isinstance(finalized, dict):
        return []
    receipt = finalized.get("tour_plan_receipt") or {}
    return [b for b in receipt.get("bindings") or [] if isinstance(b, dict)]


def _binding_fids(finalized: dict) -> set[str]:
    """Every candidate the Reasoner's tour-plan receipt bound."""
    return {
        cand["feature_id"]
        for binding in receipt_bindings(finalized)
        for cand in binding.get("candidates") or []
        if isinstance(cand, dict) and isinstance(cand.get("feature_id"), str) and cand["feature_id"]
    }


def _observation_evidence_fids(observations_with_verdicts: list[dict]) -> set[str]:
    """Every graph object this stop's observations and verdicts name."""
    out: set[str] = set()

    def add(fid: object) -> None:
        clean = _evidence_fid(fid)
        if clean is not None:
            out.add(clean)

    for entry in observations_with_verdicts:
        if not isinstance(entry, dict):
            continue
        obs = entry.get("observation") or {}
        if isinstance(obs, dict):
            add(obs.get("target_fid"))
        verdict = entry.get("verdict") or {}
        if isinstance(verdict, dict):
            for key in ("satisfying_fid", "candidate_fid", "target_fid", "memory_key"):
                add(verdict.get(key))
    return out


def _leaf_ids(questions: list) -> set[str]:
    """The ids of a Reasoner's leaf questions."""
    return {
        str(n.get("id"))
        for n in questions
        if isinstance(n, dict) and n.get("kind") == "leaf" and n.get("id")
    }


def _sweep_by_fid(
    seen_records: list,
    valid_leaf_ids: set[str],
    evidence_fids: set[str],
) -> dict[str, list[dict]]:
    """The graph's checks grouped by the candidate they check, keeping only
    those under the Reasoner's own leaves; each candidate is added to
    ``evidence_fids``."""
    sweep_by_fid: dict[str, list[dict]] = {}
    for rec in seen_records:
        if not isinstance(rec, dict):
            continue
        qid = rec.get("question_id") or ""
        if qid and qid not in valid_leaf_ids:
            continue
        fid = rec.get("candidate_fid") or rec.get("anchor_fid")
        if not isinstance(fid, str) or not fid:
            continue
        clean = _evidence_fid(fid)
        if clean is not None:
            evidence_fids.add(clean)
        sweep_by_fid.setdefault(fid, []).append(rec)
    return sweep_by_fid


def _resolve_leaves(
    observations_with_verdicts: list[dict], questions: list
) -> list[dict]:
    """Each observation with its question ids resolved into the Reasoner's
    leaf payloads, so the packet shows the Reasoner what it asked about."""
    leaf_index: dict[str, dict] = {
        str(n["id"]): n
        for n in questions
        if isinstance(n, dict)
        and n.get("kind") == "leaf"
        and isinstance(n.get("id"), str)
    }
    resolved: list[dict] = []
    for entry in observations_with_verdicts:
        obs_dict = dict(entry.get("observation") or {})
        obs_dict["resolved_leaves"] = [
            leaf_index[qid]
            for qid in obs_dict.get("question_ids") or []
            if isinstance(qid, str) and qid in leaf_index
        ]
        resolved.append(
            {"observation": obs_dict, "verdict": entry.get("verdict") or {}}
        )
    return resolved


def reasoner_round(
    state: Any,
    lock: Any,
    *,
    rid: int,
    prep: StopPrep,
    cancel_event: threading.Event,
    reasoner_lock: Callable[[], Any],
    cfg: Any,
    legal_targets: Callable[[], set[str]],
    world_xy: Callable[[str], tuple[float, float] | None],
) -> tuple[Any | None, str | None]:
    """One persistent-reasoner round for ``rid`` against the stop's
    immutable ``prep``.

    Returns ``(reply, packet)``; ``(None, None)`` means the round was
    skipped (this rid already saw this stop, or it has no reasoner) or its
    stop round closed before it finished. ``reasoner_lock()`` returns the
    rid's own lock, which serialises rounds against the same Reasoner;
    ``legal_targets`` and ``world_xy`` are the loop's, called with ``lock``
    held. A round ``cancel_event`` closes first is undone: its stop and its
    transcript turns are taken back.
    """
    from worlds.search.reasoning.packets import (
        build_stop_decision_packet,
    )
    from worlds.llm.http import CallCancelled
    from worlds.search.reasoning.reasoner_loop import (
        CarryOnReply,
        advance_reasoner_one_round,
    )

    stop_id = prep.stop_id
    pose_xy = (float(prep.pose_xy[0]), float(prep.pose_xy[1]))

    with lock:
        if cancel_event.is_set():
            return (None, None)
        reasoner = state.reasoners.get(rid)
        history_list = state.reasoner_stop_history.setdefault(rid, [])
        if stop_id in history_list:
            # Idempotency guard: same stop, same reasoner; skip.
            return (None, None)
        history_list.append(stop_id)
        grounded = _binding_fids(state.reasoner_finalized.get(rid) or {})
        grounded |= legal_targets()
    evidence_grounded_fids = _observation_evidence_fids(prep.observations_with_verdicts)
    if evidence_grounded_fids:
        grounded.update(evidence_grounded_fids)
    if reasoner is None:
        return (None, None)

    # Build the question-tree / sweep rollups for this reasoner's view
    # of the stop. The block walks the sweep archive as it stood when
    # this stop's prep finished, so the reasoner sees what this stop and
    # every prior one produced, grouped under each leaf in its Question
    # forest, whatever a later stop's prep has appended since.
    questions_for_rid = list(state.reasoner_questions.get(rid) or [])
    valid_leaf_ids_for_rid = _leaf_ids(questions_for_rid)
    candidate_fids: list[str] = []
    with lock:
        for obs in state.reasoner_observations.get(rid) or []:
            if not isinstance(obs, dict):
                continue
            fid = obs.get("target_fid")
            if isinstance(fid, str) and fid and fid not in candidate_fids:
                candidate_fids.append(fid)
        sweep_by_fid = _sweep_by_fid(
            state.cross_pollinate_records[: prep.sweep_records_seen],
            valid_leaf_ids_for_rid,
            evidence_grounded_fids,
        )
        prior_extension_request = state.judge_last_extension
    if evidence_grounded_fids:
        grounded.update(evidence_grounded_fids)

    with lock:
        in_view = detections_in_view(
            state, frame_idx=prep.frame_idx, pose_xy=pose_xy, world_xy=world_xy
        )
    packet = build_stop_decision_packet(
        stop_id=stop_id,
        pose_xy=pose_xy,
        alt_m=float(prep.alt_m),
        step_idx=int(prep.step_idx),
        observations_with_verdicts=_resolve_leaves(
            prep.observations_with_verdicts, questions_for_rid
        ),
        questions=questions_for_rid,
        candidate_fids=candidate_fids,
        sweep_by_fid=sweep_by_fid,
        examiner_enabled=bool(cfg.examiner_enabled),
        prior_extension_request=prior_extension_request,
        detections_in_view=in_view,
    )

    with reasoner_lock():
        reasoner.cancel_event = cancel_event
        turns_before = len(reasoner.messages)
        try:
            reply = advance_reasoner_one_round(
                reasoner=reasoner,
                user_message=packet,
                ctx=prep.ctx.for_another_reader(),
                grounded_fids=grounded,
                valid_leaf_ids=valid_leaf_ids_for_rid,
                max_tool_turns=int(
                    getattr(cfg, "agent_max_tool_turns_per_stop", 6)
                ),
                rid_tag=f"r{rid}",
            )
        except CallCancelled as exc:
            # The stop's round closed; the round is undone below.
            reply = CarryOnReply(note=f"cancelled: {exc}")
        with lock:
            if cancel_event.is_set():
                del reasoner.messages[turns_before:]
                history_list.remove(stop_id)
                return (None, None)
            if isinstance(reply, CarryOnReply) and reply.lost_to_transport:
                state.stop_rounds_lost_to_transport += 1
    return (reply, packet)


def finalize_stop(
    state: Any,
    lock: Any,
    *,
    prep: StopPrep,
    alive_rids: list[int],
    replies_by_rid: dict[int, Any],
    packets_by_rid: dict[int, str],
    workdir: Path | str | None,
) -> None:
    """Fold the per-rid replies into the state, release the stop's
    perception, and persist the per-stop artefacts. Called exactly once per
    stop, in tour order, after every Reasoner's round for the stop has
    finished, so ``stop_round_seq`` advances once per stop in tour order.
    """
    from worlds.search.reasoning.reasoner_loop import (
        RecordEvidenceReply,
    )

    # Carry-on replies leave the prior candidate list in place; the
    # tour is immutable mid-flight so there is no observation /
    # plan mutation here. The candidate list overwrite IS the
    # commit; the end-of-tour judge reads it.
    with lock:
        s = state
        for rid, reply in replies_by_rid.items():
            if isinstance(reply, RecordEvidenceReply):
                s.reasoner_candidates[int(rid)] = list(reply.candidates)
        # Every reader of the stop's frame and masks has run.
        s.perception_by_step.pop(int(prep.frame_idx), None)
        s.stop_round_seq += 1
        stop_seq_idx = int(s.stop_round_seq - 1)
        compile_turn = int(s.compile_seq)

    # Persist per-stop artefacts under
    # ``compile/turn_<turn>/stop_<stop_seq>/`` and per-reasoner
    # evidence under ``flight/turns/turn_<turn>/h<rid>/evidence.json``.
    # The ``flight/turns/.../evidence.json`` mirror records how each
    # reasoner's ranking evolved, stop by stop.
    if workdir is not None:
        turn_dir = f"turn_{max(0, compile_turn - 1):04d}"
        _write_stop_round(
            Path(workdir) / "compile" / turn_dir / f"stop_{stop_seq_idx:03d}",
            prep=prep,
            replies_by_rid=replies_by_rid,
            packets_by_rid=packets_by_rid,
        )
        # Evidence mirror. Overwrites per stop; this file's
        # contents at tour end are each reasoner's current best
        # candidate list, the list the judge reads from state.
        with lock:
            candidates_by_rid = {
                int(rid): list(
                    state.reasoner_candidates.get(int(rid)) or []
                )
                for rid in alive_rids
            }
        _write_evidence_mirror(
            Path(workdir) / "flight" / "turns" / turn_dir,
            prep=prep,
            stop_seq_idx=stop_seq_idx,
            candidates_by_rid=candidates_by_rid,
            replies_by_rid=replies_by_rid,
        )

    return None


def _write_stop_round(
    stop_dir: Path,
    *,
    prep: StopPrep,
    replies_by_rid: dict[int, Any],
    packets_by_rid: dict[int, str],
) -> None:
    """``stop_round.json`` (the stop, its observations with their verdicts,
    every reply) and ``agent_replies/r<i>.json`` (each reply with the packet
    it answered)."""
    payload = {
        "stop_id": prep.stop_id,
        "step_idx": int(prep.step_idx),
        "pose_xy": [float(prep.pose_xy[0]), float(prep.pose_xy[1])],
        "alt_m": float(prep.alt_m),
        "heading_deg": float(prep.heading_deg),
        "observations_with_verdicts": prep.observations_with_verdicts,
        "replies": {
            str(rid): _stop_reply_to_dict(reply)
            for rid, reply in replies_by_rid.items()
        },
    }
    _atomic_write_json(stop_dir / "stop_round.json", payload)
    for rid, reply in replies_by_rid.items():
        _atomic_write_json(
            stop_dir / "agent_replies" / f"r{rid}.json",
            {
                "rid": int(rid),
                "stop_id": prep.stop_id,
                "reply": _stop_reply_to_dict(reply),
                "packet": packets_by_rid.get(rid, ""),
            },
        )


def _write_evidence_mirror(
    flight_turn_dir: Path,
    *,
    prep: StopPrep,
    stop_seq_idx: int,
    candidates_by_rid: dict[int, list],
    replies_by_rid: dict[int, Any],
) -> None:
    """``r<i>/evidence.json``: each alive Reasoner's ranking as it stands
    after this stop, its leader and alternatives."""
    from worlds.search.reasoning.reasoner_loop import (
        RecordEvidenceReply,
    )

    for rid, cands in candidates_by_rid.items():
        reply = replies_by_rid.get(rid)
        rationale = (
            reply.rationale
            if isinstance(reply, RecordEvidenceReply)
            else ""
        )
        cand_dicts = [candidate_belief_to_dict(c) for c in cands]
        leader_dict = cand_dicts[0] if cand_dicts else None
        alt_dicts = cand_dicts[1:] if len(cand_dicts) > 1 else []
        _atomic_write_json(
            flight_turn_dir / f"r{rid}" / "evidence.json",
            {
                "rid": int(rid),
                "stop_id": prep.stop_id,
                "step_idx": int(prep.step_idx),
                "stop_seq_idx": stop_seq_idx,
                "rationale": rationale,
                "leader": leader_dict,
                "alternatives": alt_dicts,
                "candidates": cand_dicts,
            },
        )


def _atomic_write_json(path: Path, payload: dict) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        with tmp.open("w") as fh:
            json.dump(payload, fh, indent=2)
        tmp.replace(path)
    except OSError as e:
        log.warning("stop artefact write failed at %s: %s", path, e)


def _stop_reply_to_dict(reply: Any) -> dict:
    """Serialise one :class:`AgentReply` for persistence."""
    from worlds.search.reasoning.reasoner_loop import (
        CarryOnReply,
        RecordEvidenceReply,
    )

    if isinstance(reply, RecordEvidenceReply):
        return {
            "kind": "record_evidence",
            "rationale": reply.rationale,
            "candidates": [candidate_belief_to_dict(c) for c in reply.candidates],
        }
    if isinstance(reply, CarryOnReply):
        return {"kind": "carry_on", "note": reply.note}
    return {"kind": "unknown", "repr": repr(reply)}


def candidate_belief_to_dict(c: Any) -> dict:
    """Serialise a CandidateBelief for persistence and the judge's
    prompt block. Single source of truth so the shape
    matches every consumer.
    """
    return {
        "target_fid": c.target_fid,
        "rank": int(c.rank),
        "prose_belief": c.prose_belief,
        "question_verdicts": [
            {
                "question_id": v.question_id,
                "verdict": v.verdict,
                "evidence": v.evidence,
            }
            for v in c.question_verdicts
        ],
    }
