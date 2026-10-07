"""The viewpoint picker and the collective-coverage tour planner.

The picker places an orthographic nadir pose over each target. Upstream
CityNav's view square is altitude-driven (side = 2*(z - ground_level)) and
yaw-rotated; pitch is always nadir, so a pick is "fly directly over the
target's centroid at the in-band altitude the runtime already sampled".

Given a batch of ``ViewpointRequest`` objects, pick a minimum-cost
ordered subset of poses such that every req's target is covered by at
least one chosen pose. Solves the set-cover-with-TSP problem in one
shot: the objective is the Hamiltonian-path length from ``start_xy``
through the chosen subset, the constraint is "every req must be
covered."

Primary solver: OR-tools CP-SAT with ``add_circuit`` for the tour
structure and linear coverage constraints. Optimal at the scale it
runs at (5-15 reqs, one candidate each).

The solve is bounded in CP-SAT's deterministic time on one worker, never
by the wall clock, so the cover is a function of its input: a solve that
stops short of an optimality proof returns the same FEASIBLE cover on any
machine. The solve's status (OPTIMAL or FEASIBLE) is logged.

Fallback: greedy weighted set-cover with insertion-cost tie-break, when
CP-SAT returns INFEASIBLE or no solution within its deterministic-time
budget; the log line then names ``greedy``. A CP-SAT crash or a missing
``ortools`` raises. Approximation factor is ``ln(n_reqs)`` for the cover;
the tie-break uses the marginal tour-length increase to keep the path tight.

"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any, Sequence

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ViewpointRequest:
    """One grounded leaf's input to ``pick_viewpoint_set`` (built by
    ``tour_synth._build_viewpoint_request_for_leaf``): where the target is,
    the altitude to view it from, and the block's ground datum.

    Fields:
        target_xy: world (x, y) centroid of the target; the pose sits
            over it.
        altitude_hint_m: the per-episode in-band altitude the runtime
            will be flying at, output verbatim.
        ground_z_m: the block's ground datum, which with the altitude
            sizes the view square.
    """

    target_xy: tuple[float, float]
    altitude_hint_m: float
    ground_z_m: float


@dataclass(frozen=True)
class CandidatePose:
    """One candidate pose plus the set of observations it covers.

    ``pick_viewpoint_set`` yields a list of these for a batch of requests. The
    planner consumes the pool and picks a minimum cover whose total
    Hamiltonian path length from the start pose is minimum.

    ``coverage`` is the set of ``req_key`` strings (one per
    ``ViewpointRequest`` the caller numbered in the request batch).
    The caller owns key minting; the picker only reads / unions /
    intersects them.
    """

    pose_xy: tuple[float, float]
    altitude_m: float
    yaw_deg: float
    coverage: frozenset[str]


# Safety margin on the view-square half-side, in metres, so a target at the
# square's very edge does not count as covered.
_ORTHO_MARGIN_M = 5.0


def pick_viewpoint_set(
    reqs: Sequence[ViewpointRequest],
    req_keys: Sequence[str],
) -> list[CandidatePose]:
    """One candidate per req at its target centroid; coverage is
    every req whose target xy lands in this candidate's view square.

    The view square is altitude-driven (upstream's
    ``side = 2 * (alt - GROUND_LEVEL[map])``); ``req.ground_z_m`` is the
    per-block upstream ground datum. It is the same scalar the crop
    itself uses, so the picker reads no per-object height prior
    (nothing CityNav does not grant the agent). A safety margin of
    ``_ORTHO_MARGIN_M`` shrinks the half-side.
    """
    candidates: list[CandidatePose] = []
    for req_i in reqs:
        half_side = max(0.0, float(req_i.altitude_hint_m) - req_i.ground_z_m - _ORTHO_MARGIN_M)
        tx_i, ty_i = float(req_i.target_xy[0]), float(req_i.target_xy[1])
        coverage: set[str] = set()
        for j, req_j in enumerate(reqs):
            tx_j, ty_j = float(req_j.target_xy[0]), float(req_j.target_xy[1])
            if abs(tx_j - tx_i) <= half_side and abs(ty_j - ty_i) <= half_side:
                coverage.add(req_keys[j])
        candidates.append(
            CandidatePose(
                pose_xy=(tx_i, ty_i),
                altitude_m=float(req_i.altitude_hint_m),
                yaw_deg=0.0,
                coverage=frozenset(coverage),
            )
        )
    log.info(
        "pick_viewpoint_set: n_reqs=%d n_candidates=%d max_coverage=%d",
        len(reqs),
        len(candidates),
        max((len(c.coverage) for c in candidates), default=0),
    )
    return candidates


# CP-SAT works on integer objectives; we scale Euclidean distances to
# 1 mm resolution (multiply by 1000). The tour length is well below
# ~2^31, so int32 overflow is not a concern.
_SCALE_M_TO_MM = 1000

# CP-SAT's budget in its deterministic-time units (a work count, about a
# second each on a typical core), so the cover never depends on the clock.
# CP-SAT is exact at this scale (5-15 reqs, one candidate each); the greedy
# cover answers when it finds no solution within the budget.
_CP_SAT_DETERMINISTIC_TIME = 5.0


def plan_collective_tour(
    reqs: Sequence[ViewpointRequest],
    start_xy: tuple[float, float],
    req_keys: Sequence[str] | None = None,
) -> list[CandidatePose]:
    """Pick the ordered set of poses with minimum tour length whose
    union covers every req's target, in tour order; the solver used, its
    status, the pool size and the selected count are logged. Every req is
    coverable: the pool holds a pose over each req's own target
    (:func:`pick_viewpoint_set`).

    ``req_keys`` defaults to stringified indices ``["0", "1", ...]``.
    """
    if not reqs:
        return []

    if req_keys is None:
        keys: list[str] = [str(i) for i in range(len(reqs))]
    else:
        keys = list(req_keys)
        if len(keys) != len(reqs):
            raise ValueError(
                "plan_collective_tour: len(req_keys) != len(reqs); "
                f"{len(keys)} vs {len(reqs)}"
            )

    pool = pick_viewpoint_set(reqs, keys)
    solver, status = "cp_sat", None
    selected: list[CandidatePose] = []
    result = _solve_cp_sat(pool, keys, start_xy)
    if result is not None:
        selected, status = result["selected"], result["status"]

    if not selected:
        log.info("plan_collective_tour: CP-SAT returned no solution; falling back to greedy")
        selected = _solve_greedy(pool, keys, start_xy)
        solver = status = "greedy"

    log.info(
        "plan_collective_tour: solver=%s status=%s reqs=%d pool=%d selected=%d",
        solver,
        status,
        len(reqs),
        len(pool),
        len(selected),
    )
    return selected


def _solve_cp_sat(
    pool: list[CandidatePose],
    req_keys: list[str],
    start_xy: tuple[float, float],
) -> dict[str, Any] | None:
    """CP-SAT primal solve. Returns ``None`` on INFEASIBLE / UNKNOWN.

    Model:
      - Boolean ``x[c]`` for each candidate: "is selected".
      - For each req r: ``sum(x[c] for c in candidates_covering(r)) >= 1``.
      - ``add_circuit`` over nodes ``[0..n_pool]`` (0 = start) with
        self-loop ``x[c] = False`` semantics on each candidate node.
      - Objective: ``start -> selected... -> back-to-start`` tour
        length (the closing edge cost is 0 so this is effectively an
        OPEN path from start through the selected subset).
    """
    from ortools.sat.python import cp_model

    n_cands = len(pool)
    model = cp_model.CpModel()
    x = [model.NewBoolVar(f"x_{c}") for c in range(n_cands)]

    # Coverage constraints: every req has a covering candidate, its own.
    for r_key in req_keys:
        model.Add(sum(x[c] for c in range(n_cands) if r_key in pool[c].coverage) >= 1)

    # add_circuit arcs:
    #   - self-loop (c+1, c+1, x[c].Not())  "skip if not selected"
    #   - start -> cand:  (0, c+1, start_to_c[c])
    #   - cand -> start:  (c+1, 0, c_to_start[c])
    #   - cand -> cand:   (i+1, j+1, edge[i,j])
    arcs: list[tuple[int, int, Any]] = []
    for c in range(n_cands):
        arcs.append((c + 1, c + 1, x[c].Not()))

    start_to_c = [model.NewBoolVar(f"arc_s_{c}") for c in range(n_cands)]
    c_to_start = [model.NewBoolVar(f"arc_{c}_s") for c in range(n_cands)]
    for c in range(n_cands):
        arcs.append((0, c + 1, start_to_c[c]))
        arcs.append((c + 1, 0, c_to_start[c]))

    edge_vars: dict[tuple[int, int], Any] = {}
    for i in range(n_cands):
        for j in range(n_cands):
            if i == j:
                continue
            v = model.NewBoolVar(f"arc_{i}_{j}")
            edge_vars[(i, j)] = v
            arcs.append((i + 1, j + 1, v))

    model.AddCircuit(arcs)

    # Objective: open-path length from start through selected candidates.
    # The closing arc (cand -> start) is in the model so add_circuit can
    # close the loop, but we give it 0 cost so it doesn't contribute.
    obj_terms = []
    sx, sy = float(start_xy[0]), float(start_xy[1])
    for c in range(n_cands):
        px, py = pool[c].pose_xy
        d_mm = max(1, int(round(math.hypot(px - sx, py - sy) * _SCALE_M_TO_MM)))
        obj_terms.append(d_mm * start_to_c[c])
    for (i, j), v in edge_vars.items():
        pi = pool[i].pose_xy
        pj = pool[j].pose_xy
        d_mm = max(
            1,
            int(round(math.hypot(pj[0] - pi[0], pj[1] - pi[1]) * _SCALE_M_TO_MM)),
        )
        obj_terms.append(d_mm * v)
    # Closing arcs cost 0 (open-path equivalence).
    model.Minimize(sum(obj_terms))

    solver = cp_model.CpSolver()
    # A deterministic-time budget, not a wall-clock one: the incumbent at
    # the limit is the same on every machine and under any load.
    solver.parameters.max_deterministic_time = _CP_SAT_DETERMINISTIC_TIME
    # Single-threaded: CP-SAT's internal worker threads segfault when Solve() is
    # called from a Python worker thread (the reasoner pool), and one worker
    # under a deterministic budget is reproducible.
    solver.parameters.num_search_workers = 1

    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        log.info(
            "_solve_cp_sat: status=%s; no feasible solution",
            solver.StatusName(status),
        )
        return None

    # Walk the circuit from start to extract the tour order.
    selected: list[CandidatePose] = []
    visited: set[int] = {0}
    cur = 0
    # Defensive iteration bound (the circuit has at most n_cands+1 nodes).
    for _ in range(n_cands + 2):
        next_node: int | None = None
        if cur == 0:
            for c in range(n_cands):
                if solver.Value(start_to_c[c]):
                    next_node = c + 1
                    break
        else:
            cand_i = cur - 1
            for j in range(n_cands):
                if j == cand_i:
                    continue
                if solver.Value(edge_vars[(cand_i, j)]):
                    next_node = j + 1
                    break
            if next_node is None and solver.Value(c_to_start[cand_i]):
                next_node = 0
        if next_node is None or next_node in visited:
            break
        visited.add(next_node)
        if next_node == 0:
            break
        selected.append(pool[next_node - 1])
        cur = next_node

    return {
        "selected": selected,
        "status": solver.StatusName(status),
    }


def _solve_greedy(
    pool: list[CandidatePose],
    req_keys: list[str],
    start_xy: tuple[float, float],
) -> list[CandidatePose]:
    """Weighted greedy set-cover with insertion-cost tie-break.

    At each step, pick the candidate that maximises
    ``|coverage ∩ uncovered|``, tie-breaking on the lowest
    marginal-insertion cost to the current ordered tour. ``ln(m)``
    approximation factor on the cover, heuristic on the tour length.
    """
    selected: list[CandidatePose] = []
    uncovered: set[str] = set(req_keys)
    while uncovered:
        best_idx: int | None = None
        best_gain = -1
        best_insert_cost = math.inf
        best_insert_pos = 0
        for c_idx, cand in enumerate(pool):
            if cand in selected:
                continue
            gain = len(cand.coverage & uncovered)
            if gain <= 0:
                continue
            insert_cost, insert_pos = _best_insertion(selected, cand.pose_xy, start_xy)
            if (gain, -insert_cost) > (best_gain, -best_insert_cost):
                best_idx = c_idx
                best_gain = gain
                best_insert_cost = insert_cost
                best_insert_pos = insert_pos
        if best_idx is None:
            break
        chosen = pool[best_idx]
        selected.insert(best_insert_pos, chosen)
        uncovered -= chosen.coverage
    return selected


def _best_insertion(
    selected: list[CandidatePose],
    new_pose: tuple[float, float],
    start_xy: tuple[float, float],
) -> tuple[float, int]:
    """Return the minimum marginal tour-length increase and the best
    insertion position for placing ``new_pose`` somewhere on the
    ordered path ``start -> selected[0] -> selected[1] -> ...``.

    For an empty ``selected``, this is just the distance from start.
    """
    nx, ny = float(new_pose[0]), float(new_pose[1])
    sx, sy = float(start_xy[0]), float(start_xy[1])
    if not selected:
        return (math.hypot(nx - sx, ny - sy), 0)

    best_delta = math.inf
    best_pos = 0
    # Path nodes: [start, selected[0], selected[1], ..., selected[-1]]
    nodes = [(sx, sy)] + [(float(c.pose_xy[0]), float(c.pose_xy[1])) for c in selected]
    # Insert between nodes[i] and nodes[i+1] for i in [0..len-1], or
    # append after nodes[-1].
    for i in range(len(nodes) - 1):
        ax, ay = nodes[i]
        bx, by = nodes[i + 1]
        d_ab = math.hypot(bx - ax, by - ay)
        d_anew = math.hypot(nx - ax, ny - ay)
        d_newb = math.hypot(bx - nx, by - ny)
        delta = d_anew + d_newb - d_ab
        if delta < best_delta:
            best_delta = delta
            best_pos = i  # insert at position i in the SELECTED list
    # Append at the end
    lx, ly = nodes[-1]
    append_delta = math.hypot(nx - lx, ny - ly)
    if append_delta < best_delta:
        best_delta = append_delta
        best_pos = len(selected)
    return (best_delta, best_pos)


__all__ = ["plan_collective_tour"]
