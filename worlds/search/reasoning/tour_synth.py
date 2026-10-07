"""Tour synthesis: the kept plans into one fixed visit list (§III-C "Tour synthesis", Algorithm 1 lines 4–5).

Each kept Reasoner's Ask plan is read as one :class:`ReasonerPlan`
(:func:`plans_from_tour_plans`). :func:`synthesize_tour` covers the object
of every observed leaf with nadir, north-up views
(:func:`dedup_and_aggregate_collective`, ``perception.viewpoint``), then
orders the stops along the shortest open path from the start
(:func:`shortest_hamiltonian_path`). Every stop is visited; its
``observations`` are what the Examiner grades there.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from worlds.perception.viewpoint.planner import plan_collective_tour
from worlds.sws.spatial import cell_centre_xy

log = logging.getLogger(__name__)

# Most stops Held-Karp orders exactly; a longer tour is ordered by 2-opt.
_HAMILTON_DP_CEILING = 20
# Pruning slack of the Held-Karp walk, which still accepts only the exact
# least length: far above float rounding of a summed path, far below a 5 m
# lattice step.
_TIE_SLACK_M = 1e-6


# CityNav's action space (vlnce/actions.py upstream): MOVE_FORWARD 5 m,
# TURN 30 degrees, GO_UP/DOWN 2 m.
_FORWARD_STEP_M = 5.0
_YAW_STEP_DEG = 30.0
_ALT_STEP_M = 2.0


@dataclass
class Observation:
    """What the Examiner looks at (a graph feature or detection) and the
    ids of the leaf questions it grades about it; ``priority`` in [0, 1],
    ``intel_target`` an operator-facing label."""

    target_fid: str
    question_ids: list[str] = field(default_factory=list)
    priority: float = 0.5
    intel_target: str = ""


@dataclass
class ReasonerPlan:
    """One Reasoner's question forest and the observations citing its leaves."""

    rid: int
    observations: list[Observation] = field(default_factory=list)
    questions: list[dict] = field(default_factory=list)


def plans_from_tour_plans(*, finalized: list[dict]) -> list[ReasonerPlan]:
    """One ``ReasonerPlan`` per finalized record, from its ``questions`` and
    its ``tour_plan_observations`` (already cleaned by
    ``question_tree.clean_observations``)."""
    return [
        ReasonerPlan(
            rid=int(rec["reasoner_id"]),
            observations=[Observation(**o) for o in rec.get("tour_plan_observations") or []],
            questions=[dict(n) for n in rec.get("questions") or [] if isinstance(n, dict)],
        )
        for rec in finalized
    ]


def is_reasoner_plan_broken(plan: "ReasonerPlan") -> bool:
    """A plan is broken when it has no observations (Ask's validators keep
    only observations that reach a grounded leaf)."""
    return not plan.observations


@dataclass
class TourStop:
    """One stop: a pose ``(x, y, alt_m, heading_deg)`` and the observations
    the Examiner grades there."""

    stop_id: str
    pose: tuple[float, float, float, float]
    observations: list[Observation] = field(default_factory=list)


def _snap_to_lattice(pose: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    """Snap a pose to world multiples of the CityNav action steps, heading
    wrapped into ``[0, 360)``."""
    x, y, alt_m, heading_deg = pose
    x_snap = round(float(x) / _FORWARD_STEP_M) * _FORWARD_STEP_M
    y_snap = round(float(y) / _FORWARD_STEP_M) * _FORWARD_STEP_M
    alt_snap = round(float(alt_m) / _ALT_STEP_M) * _ALT_STEP_M
    heading_snap = (round(float(heading_deg) / _YAW_STEP_DEG) * _YAW_STEP_DEG) % 360.0
    return (x_snap, y_snap, alt_snap, heading_snap)


def _target_xy(
    graph: Any,
    target_fid: str,
    bounds: tuple[float, float, float, float],
    cell_size_m: float,
) -> tuple[float, float] | None:
    """A graph object's world (x, y), its centroid cell's centre; ``None``
    when the graph does not hold ``target_fid``."""
    node = graph.nodes.get(target_fid)
    if node is None:
        return None
    centroid = node.centroid
    return cell_centre_xy(
        float(centroid[0]), float(centroid[1]), (float(bounds[0]), float(bounds[1])), float(cell_size_m)
    )


def _per_leaf_entries(
    plans: list["ReasonerPlan"],
) -> list[dict]:
    """One entry per leaf an observation lists, with the observation's
    priority, label and target, sorted by (reasoner, observation, leaf) so
    the planner sees the same key sequence in every process."""
    entries: list[dict] = []
    for plan in plans:
        leaves_by_id = {node["id"]: node for node in plan.questions if node.get("kind") == "leaf"}
        for obs_idx, obs in enumerate(plan.observations):
            for qid in obs.question_ids:
                entries.append(
                    {
                        "req_key": f"r{plan.rid}__obs{obs_idx:03d}__leaf__{qid}",
                        "rid": plan.rid,
                        "obs_idx": obs_idx,
                        "leaf_id": qid,
                        "referent_fid": leaves_by_id[qid]["referent_fid"],
                        "priority": obs.priority,
                        "intel_target": obs.intel_target,
                        "obs_target_fid": obs.target_fid,
                    }
                )
    entries.sort(key=lambda e: (e["rid"], e["obs_idx"], e["leaf_id"]))
    return entries


def _build_viewpoint_request_for_leaf(
    entry: dict,
    runtime_graph: Any,
    bounds: tuple[float, float, float, float],
    cell_size_m: float,
    altitude_m: float,
    ortho_ground_z_m: float,
) -> Any | None:
    """A ``ViewpointRequest`` over the leaf's observation target.
    ``ortho_ground_z_m`` is the block's ground datum (``GROUND_LEVEL[map]``),
    which sizes the view square (``side = 2 * (alt - ground)``)."""
    from worlds.perception.viewpoint import ViewpointRequest

    target_fid = entry["obs_target_fid"]
    target_xy = _target_xy(runtime_graph, target_fid, bounds, cell_size_m)
    if target_xy is None:
        log.warning(
            "_build_viewpoint_request_for_leaf: leaf=%s target=%s not in the graph",
            entry["leaf_id"],
            target_fid,
        )
        return None

    return ViewpointRequest(
        target_xy=target_xy,
        altitude_hint_m=float(altitude_m),
        ground_z_m=float(ortho_ground_z_m),
    )


def _leaves_to_synthetic_observations(
    leaves_at_stop: list[dict],
) -> list[Observation]:
    """One Observation per target at a stop: the union of its leaves' ids,
    the max of their priorities."""
    by_target: dict[str, Observation] = {}
    for leaf in leaves_at_stop:
        target = leaf["obs_target_fid"]
        obs = by_target.setdefault(target, Observation(target_fid=target, priority=0.0))
        if leaf["leaf_id"] not in obs.question_ids:
            obs.question_ids.append(leaf["leaf_id"])
        obs.priority = max(obs.priority, leaf["priority"])
        obs.intel_target = obs.intel_target or leaf["intel_target"]
    return sorted(by_target.values(), key=lambda o: (-o.priority, o.target_fid))


def dedup_and_aggregate_collective(
    plans: list[ReasonerPlan],
    *,
    runtime_graph: Any,
    bounds: tuple[float, float, float, float],
    cell_size_m: float,
    altitude_m: float,
    ortho_ground_z_m: float,
    start_xy: tuple[float, float],
) -> list[TourStop]:
    """The stops covering every observed leaf: one ``ViewpointRequest`` per
    leaf, ``plan_collective_tour`` picks the minimum-length cover (a nadir
    pose serves every leaf whose object falls in its view square), and each
    chosen pose becomes a lattice-snapped ``TourStop``.
    """
    eligible: list[tuple[dict, Any]] = []
    for entry in _per_leaf_entries(plans):
        vp_req = _build_viewpoint_request_for_leaf(
            entry, runtime_graph, bounds, cell_size_m, altitude_m, ortho_ground_z_m
        )
        if vp_req is not None:
            eligible.append((entry, vp_req))

    if not eligible:
        return []

    entry_by_key = {entry["req_key"]: entry for entry, _ in eligible}
    ordered_cands = plan_collective_tour(
        [vp_req for _, vp_req in eligible], start_xy, [entry["req_key"] for entry, _ in eligible]
    )

    stops: list[TourStop] = []
    for cand in ordered_cands:
        leaves_at_stop = sorted(
            (entry_by_key[k] for k in sorted(cand.coverage)),
            key=lambda lf: (-lf["priority"], lf["referent_fid"], lf["leaf_id"]),
        )
        pose = _snap_to_lattice((cand.pose_xy[0], cand.pose_xy[1], cand.altitude_m, cand.yaw_deg))
        stops.append(
            TourStop(stop_id="", pose=pose, observations=_leaves_to_synthetic_observations(leaves_at_stop))
        )

    stops.sort(key=lambda s: (-s.observations[0].priority, s.observations[0].target_fid))
    return stops


# Stop ordering: shortest open path under straight-line distance.
def _build_time_matrix(
    *,
    stops: list[TourStop],
    start_xy: tuple[float, float],
) -> np.ndarray:
    """The ``(n+1) x (n+1)`` straight-line distance matrix (m) over
    ``(start, *stops)``."""
    n = len(stops)
    poses = [(float(start_xy[0]), float(start_xy[1]))] + [
        (float(s.pose[0]), float(s.pose[1])) for s in stops
    ]
    time_matrix = np.zeros((n + 1, n + 1), dtype=np.float64)
    for i in range(n + 1):
        for j in range(n + 1):
            if i == j:
                continue
            time_matrix[i, j] = math.hypot(
                poses[i][0] - poses[j][0], poses[i][1] - poses[j][1]
            )
    return time_matrix


def _held_karp_path(time_matrix: np.ndarray, n: int) -> list[int]:
    """The lexicographically first shortest open path from the start.

    A path's length is summed leg by leg from the start (index 0) in
    floating point; among paths of the least such length, the
    lexicographically first sequence of stop indices ``[1, n]`` wins, the
    order a scan of every permutation would keep.

    Two Held-Karp tables over subset bitmasks, filled one subset size at a
    time with numpy: ``reach[mask, i]``, the shortest left-to-right sum from
    the start through ``mask`` ending at stop ``i`` (float addition is
    monotone, so its minimum is the least path length exactly), and
    ``to_go[mask, i]``, the shortest path from stop ``i`` through every stop
    outside ``mask``. A depth-first walk in lexicographic order then takes
    the first path whose sum equals that length, entering only a prefix
    whose ``to_go`` bound stays within ``_TIE_SLACK_M`` of it. O(2^n n^2).
    """
    full = (1 << n) - 1
    masks = np.arange(1 << n)
    size = np.zeros(1 << n, dtype=np.int64)
    for bit in range(n):
        size += (masks >> bit) & 1
    between_stops = time_matrix[1:, 1:]

    reach = np.full((1 << n, n), math.inf)
    for j in range(n):
        reach[1 << j, j] = time_matrix[0, j + 1]
    for k in range(1, n):
        layer = masks[size == k]
        for j in range(n):
            without_j = layer[((layer >> j) & 1) == 0]
            reach[without_j | (1 << j), j] = (
                reach[without_j] + between_stops[:, j][None, :]
            ).min(axis=1)
    shortest = float(reach[full].min())

    to_go = np.full((1 << n, n), math.inf)
    to_go[full] = 0.0
    for k in range(n - 1, 0, -1):
        layer = masks[size == k]
        for j in range(n):
            without_j = layer[((layer >> j) & 1) == 0]
            to_go[without_j] = np.minimum(
                to_go[without_j],
                between_stops[:, j][None, :] + to_go[without_j | (1 << j), j][:, None],
            )

    order: list[int] = []

    def extend(mask: int, here: int, travelled: float) -> bool:
        if mask == full:
            return travelled == shortest
        for j in range(n):
            if (mask >> j) & 1:
                continue
            reached = travelled + float(time_matrix[here, j + 1])
            if reached + to_go[mask | (1 << j), j] > shortest + _TIE_SLACK_M:
                continue
            order.append(j + 1)
            if extend(mask | (1 << j), j + 1, reached):
                return True
            order.pop()
        return False

    if not extend(0, 0, 0.0):
        raise RuntimeError("Held-Karp walk found no path of the least length")
    return order


def _two_opt_path(time_matrix: np.ndarray, n: int) -> list[int]:
    """Nearest-neighbour seed, then deterministic first-improvement 2-opt
    for at most ``4 * n`` passes."""
    max_iters = 4 * n
    visited = [False] * n
    path: list[int] = []
    cur = 0  # start node
    for _ in range(n):
        best_j = -1
        best_cost = math.inf
        for j in range(n):
            if visited[j]:
                continue
            cost = float(time_matrix[cur, j + 1])
            if cost < best_cost:
                best_cost = cost
                best_j = j
        visited[best_j] = True
        path.append(best_j + 1)
        cur = best_j + 1

    def _tour_length(p: list[int]) -> float:
        total = float(time_matrix[0, p[0]])
        for a, b in zip(p, p[1:]):
            total += float(time_matrix[a, b])
        return total

    cur_len = _tour_length(path)
    iters = 0
    improved = True
    while improved and iters < max_iters:
        improved = False
        iters += 1
        for i in range(n - 1):
            for k in range(i + 1, n):
                new_path = path[:i] + list(reversed(path[i : k + 1])) + path[k + 1 :]
                new_len = _tour_length(new_path)
                if new_len + 1e-9 < cur_len:
                    path = new_path
                    cur_len = new_len
                    improved = True
                    break
            if improved:
                break
    return path


def shortest_hamiltonian_path(
    stops: list[TourStop],
    *,
    start_xy: tuple[float, float],
) -> list[TourStop]:
    """Order ``stops`` along the shortest open path from ``start_xy``:
    exact up to ``_HAMILTON_DP_CEILING`` stops (:func:`_held_karp_path`),
    2-opt above it."""
    if not stops:
        return []
    n = len(stops)
    time_matrix = _build_time_matrix(stops=stops, start_xy=start_xy)

    if n <= _HAMILTON_DP_CEILING:
        order = _held_karp_path(time_matrix, n)
    else:
        log.warning(
            "tour: %d stops exceeds Held-Karp ceiling; 2-opt fallback",
            n,
        )
        order = _two_opt_path(time_matrix, n)

    return [stops[idx - 1] for idx in order]


def synthesize_tour(
    *,
    plans: list[ReasonerPlan],
    runtime_graph: Any,
    start_xy: tuple[float, float],
    bounds: tuple[float, float, float, float],
    cell_size_m: float,
    altitude_m: float,
    ortho_ground_z_m: float,
) -> list[TourStop]:
    """Cover (:func:`dedup_and_aggregate_collective`), then order
    (:func:`shortest_hamiltonian_path`) and number the stops. Returns ``[]``
    only when no plan has an observation whose target the graph places.
    """
    aggregate = dedup_and_aggregate_collective(
        plans,
        runtime_graph=runtime_graph,
        bounds=bounds,
        cell_size_m=cell_size_m,
        altitude_m=altitude_m,
        ortho_ground_z_m=ortho_ground_z_m,
        start_xy=start_xy,
    )
    if not aggregate:
        broken = sum(1 for p in plans if is_reasoner_plan_broken(p))
        total = len(plans)
        log.warning(
            "synthesize_tour produced empty tour: "
            "%d/%d reasoners broken; %d alive emitted no pose-resolvable observation",
            broken,
            total,
            total - broken,
        )
        return []
    ordered = shortest_hamiltonian_path(aggregate, start_xy=start_xy)
    for idx, stop in enumerate(ordered):
        stop.stop_id = f"stop_{idx:03d}"
    return ordered


def _observation_to_dict(obs: Observation) -> dict:
    return {
        "target_fid": obs.target_fid,
        "question_ids": [str(qid) for qid in obs.question_ids if isinstance(qid, str)],
        "priority": float(obs.priority),
        "intel_target": obs.intel_target,
    }


def _stop_to_dict(stop: TourStop) -> dict:
    x, y, alt_m, heading = stop.pose
    out: dict = {
        "stop_id": stop.stop_id,
        "pose": {
            "x": float(x),
            "y": float(y),
            "alt_m": float(alt_m),
            "heading_deg": float(heading),
        },
        "observations": [_observation_to_dict(o) for o in stop.observations],
    }
    return out


def reasoner_plan_to_dict(plan: ReasonerPlan, target_noun: str | None = None) -> dict:
    """Serialise one kept Reasoner's plan for ``tour.json``: its
    observations and question forest, labelled with the Interpret plan's
    ``target_noun`` (the ``ReasonerPlan`` does not carry it)."""
    return {
        "rid": int(plan.rid),
        "target_noun": target_noun,
        "observations": [{"observation": _observation_to_dict(obs)} for obs in plan.observations],
        "questions": [dict(n) for n in plan.questions if isinstance(n, dict)],
    }


def write_tour_json(stops: list[TourStop], path: Path, header: dict) -> None:
    """Atomically write the per-turn tour artefact: ``header`` (the
    instruction, ``operator_text``, and the per-Reasoner plans) and the
    stops."""
    from worlds.search.reasoning.workdir import write_json_atomic

    write_json_atomic(path, {**header, "stops": [_stop_to_dict(s) for s in stops]})


__all__ = [
    "ReasonerPlan",
    "Observation",
    "TourStop",
    "dedup_and_aggregate_collective",
    "plans_from_tour_plans",
    "reasoner_plan_to_dict",
    "shortest_hamiltonian_path",
    "synthesize_tour",
    "write_tour_json",
]
