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
import time
from typing import Any

from worlds.search.protocol import CompilerInput, RobotPose

log = logging.getLogger(__name__)


def compiler_input(
    state: Any,
    *,
    world_state: Any,
    prebake_graph: Any,
    base_features: dict,
    tile_name: str,
    tile_origin_xy: tuple[float, float],
    ortho_ground_z_m: float | None,
    instruction: str,
    pose_xy: tuple[float, float],
    altitude_m: float,
    heading_deg: float,
    step_idx: int,
) -> CompilerInput:
    """Build the per-turn CompilerInput. Shared by the fresh-compile
    and follow-on (delta) paths so both see the same live graph,
    world-state, and pose."""
    s = state
    mission = {
        "instruction": instruction,
        "target_focus": "target",
        "facts": {"named_locations": []},
    }
    # Keep WorldState aligned with the live graph snapshot and step.
    world_state.object_graph = prebake_graph
    world_state.step_index = step_idx
    robot_pose = RobotPose(
        x=float(pose_xy[0]),
        y=float(pose_xy[1]),
        z=float(altitude_m),
        yaw_deg=float(heading_deg),
        timestamp=time.time(),
    )
    sensor_spec_for_input = getattr(s, "sensor_spec", None)
    compiler_sensor_config: Any
    if sensor_spec_for_input is not None:
        compiler_sensor_config = getattr(sensor_spec_for_input, "name", None)
    else:
        compiler_sensor_config = None
    return CompilerInput(
        mission=mission,
        scene=world_state.scene,
        grid_shape=(
            int(world_state.grid_domain.height),
            int(world_state.grid_domain.width),
        ),
        features=base_features,
        tile_name=tile_name,
        graph=s.runtime_graph,
        evidence_log=list(s.evidence_log),
        world_state=world_state,
        robot_pose=robot_pose,
        tile_origin_xy=tile_origin_xy,
        cell_size_m=float(world_state.grid_domain.cell_size_m),
        sensor_config=compiler_sensor_config,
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
        for rid, reasoner in (s.reasoners or {}).items()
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
    """The receipt's target noun and habitat, recorded for the Judge's
    reading of the instruction and the pre-flight candidates; a field the
    receipt leaves empty keeps what the state holds. Caller holds the
    lock."""
    receipt = receipt or {}
    if receipt.get("target_noun"):
        state.last_target_noun = str(receipt["target_noun"])
    if receipt.get("target_habitat"):
        state.last_target_habitat = str(receipt["target_habitat"])


def arm_reasoners(state: Any, result: dict, *, instruction: str) -> None:
    """Fold one compile's result into the state. Caller holds the lock.

    A turn that kept at least one Reasoner, without error, counts as a
    compile of ``instruction``. The receipt's target noun and habitat are
    recorded for the Judge and the pre-flight candidates. Every Reasoner
    the compile returns with a persistent conversation is armed for the
    stops: its finalized record, its observations and question forest, and
    a fresh stop history; the ones the race kept are alive.
    """
    s = state
    ensemble = result.get("ensemble") or {}
    reasoners_payload = result.get("reasoners") or []

    if (result.get("alive_rids") or []) and not result.get("error"):
        s.compile_seq += 1
        s.last_intel_text = instruction

    record_target(s, result.get("receipt"))

    # Capture persistent reasoners + per-reasoner
    # plans for the per-stop rounds. Reset
    # the per-stop bookkeeping (status, history) at
    # every compile commit so a new compile turn restarts
    # the conversation lineup.
    s.reasoners = {}
    s.reasoner_status = {}
    s.reasoner_stop_history = {}
    s.reasoner_finalized = {}
    s.reasoner_alive_rids = set()
    s.reasoner_observations = {}
    s.stop_round_seq = 0
    ensemble_hyps = reasoners_payload
    alive_rids_raw = set(int(h) for h in (ensemble.get("alive_rids") or []))
    for h in ensemble_hyps:
        if not isinstance(h, dict):
            continue
        rid = h.get("reasoner_id")
        if rid is None:
            continue
        rid = int(rid)
        reasoner = h.get("_persistent_reasoner")
        if reasoner is None:
            continue
        s.reasoners[rid] = reasoner
        s.reasoner_status[rid] = "alive"
        s.reasoner_stop_history[rid] = []
        s.reasoner_finalized[rid] = dict(h)
        if rid in alive_rids_raw:
            s.reasoner_alive_rids.add(rid)
        obs_list = h.get("tour_plan_observations") or []
        s.reasoner_observations[rid] = [
            dict(o) for o in obs_list if isinstance(o, dict)
        ]
        questions_list = h.get("questions") or []
        s.reasoner_questions[rid] = [
            dict(n) for n in questions_list if isinstance(n, dict)
        ]
    if s.reasoners:
        log.info(
            "Persistent reasoners armed: %s",
            sorted(s.reasoners.keys()),
        )
