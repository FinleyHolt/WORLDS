"""The compile, from the loop's side: what the compiler is handed, and the
Reasoners it leaves armed for the stops.

Algorithm 1 lines 1-5 and §III-C, Interpretation through Tour synthesis:
``WorldsCompiler.compile`` (``reasoning/compiler.py``) launches L
Reasoners, freezes the concept union, keeps the first M valid plans and
synthesizes the tour. The loop's part, in ``SearchLoop.update_compile``,
is on either side of that call:

* before it, :func:`compiler_input` hands the compiler the turn's
  instruction, the live runtime graph and evidence log, the tile, and the
  vehicle's pose; a follow-on turn (a revised instruction mid-mission)
  reuses the live Reasoners and their Interpret plans
  (:func:`delta_reuse`), so each continues its own conversation;
* after it, :func:`arm_reasoners` records the receipt's target noun, and
  arms each kept Reasoner's persistent conversation, observations and
  question forest for the per-stop rounds (lines 7-10).

A compile turn that keeps no Reasoner leaves the instruction uncompiled, so
the next call compiles it again.
"""

from __future__ import annotations

import logging
from typing import Any

from worlds.perception.geolocate import TileFrame
from worlds.search.protocol import CompilerInput, RobotPose

log = logging.getLogger(__name__)


def compiler_input(
    state: Any,
    *,
    tile: TileFrame,
    base_features: dict,
    tile_name: str,
    ortho_ground_z_m: float,
    instruction: str,
    pose_xy: tuple[float, float],
    altitude_m: float,
    heading_deg: float,
    step_idx: int,
) -> CompilerInput:
    """Build the per-turn CompilerInput. Shared by the fresh-compile
    and follow-on (delta) paths so both see the same live graph, tile,
    and pose."""
    s = state
    mission = {"instruction": instruction}
    robot_pose = RobotPose(
        x=float(pose_xy[0]),
        y=float(pose_xy[1]),
        z=float(altitude_m),
        yaw_deg=float(heading_deg),
    )
    return CompilerInput(
        mission=mission,
        grid_shape=(int(tile.grid_shape[0]), int(tile.grid_shape[1])),
        features=base_features,
        tile_name=tile_name,
        graph=s.runtime_graph,
        evidence_log=list(s.evidence_log),
        robot_pose=robot_pose,
        tile_origin_xy=(float(tile.x_min), float(tile.y_min)),
        cell_size_m=float(tile.cell_size_m),
        step_idx=int(step_idx),
        start_altitude_m=float(altitude_m),
        ortho_ground_z_m=ortho_ground_z_m,
    )


def delta_reuse(state: Any) -> tuple[dict[int, Any], dict[int, dict]] | None:
    """What a follow-on (delta) compile reuses: the live persistent
    Reasoners by id, and each one's Interpret plan from the prior turn.
    ``None`` when no Reasoner is armed, and the caller compiles afresh."""
    s = state
    reasoners_by_rid = {
        int(rid): reasoner
        for rid, reasoner in s.reasoners.items()
        if reasoner is not None
    }
    if not reasoners_by_rid:
        return None
    plans_by_rid: dict[int, dict] = {}
    for rid in reasoners_by_rid:
        fin = s.reasoner_finalized.get(rid) or {}
        plan = fin.get("_interpret_plan")
        if isinstance(plan, dict) and plan:
            plans_by_rid[rid] = plan
    return reasoners_by_rid, plans_by_rid


def record_target(state: Any, receipt: dict | None) -> None:
    """The receipt's target noun, recorded for the pre-flight candidates; a
    receipt that leaves it empty keeps what the state holds. Caller holds
    the lock."""
    receipt = receipt or {}
    if receipt.get("target_noun"):
        state.last_target_noun = str(receipt["target_noun"])


def arm(state: Any, lineup: dict[int, tuple[Any, dict]], *, alive_rids: set[int]) -> None:
    """Replace the state's Reasoners with ``lineup``, each id's live
    Reasoner and finalized record: its conversation, a fresh stop history,
    a copy of its record, and its observations and question forest. The
    ids in ``alive_rids`` are alive. Caller holds the lock."""
    s = state
    s.reasoners = {rid: reasoner for rid, (reasoner, _) in lineup.items()}
    s.reasoner_stop_history = {rid: [] for rid in lineup}
    s.reasoner_finalized = {rid: dict(rec) for rid, (_, rec) in lineup.items()}
    s.reasoner_alive_rids = set(lineup) & alive_rids
    s.reasoner_observations = {
        rid: [dict(o) for o in rec.get("tour_plan_observations") or [] if isinstance(o, dict)]
        for rid, (_, rec) in lineup.items()
    }
    s.reasoner_questions = {
        rid: [dict(q) for q in rec.get("questions") or [] if isinstance(q, dict)]
        for rid, (_, rec) in lineup.items()
    }


def arm_reasoners(state: Any, result: dict, *, instruction: str) -> None:
    """Fold one compile's result into the state. Caller holds the lock.

    A turn that kept at least one Reasoner, without error, counts as a
    compile of ``instruction``. The receipt's target noun is recorded for
    the pre-flight candidates. Every Reasoner
    the compile returns with a persistent conversation is armed for the
    stops: its finalized record, its observations and question forest, and
    a fresh stop history; the ones the race kept are alive.
    """
    s = state
    ensemble = result.get("ensemble") or {}
    reasoners_payload = result.get("reasoners") or []

    if (ensemble.get("alive_rids") or []) and not result.get("error"):
        s.compile_seq += 1
        s.last_intel_text = instruction

    record_target(s, result.get("receipt"))

    # Every compile commit replaces the lineup: each Reasoner's
    # conversation, plans, question forest and stop history.
    s.stop_round_seq = 0
    arm(
        s,
        {
            int(rec["reasoner_id"]): (rec["_persistent_reasoner"], rec)
            for rec in reasoners_payload
            if isinstance(rec, dict)
            and rec.get("reasoner_id") is not None
            and rec.get("_persistent_reasoner") is not None
        },
        alive_rids={int(rid) for rid in (ensemble.get("alive_rids") or [])},
    )
    if s.reasoners:
        log.info(
            "Persistent reasoners armed: %s",
            sorted(s.reasoners.keys()),
        )
