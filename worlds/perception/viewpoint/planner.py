"""Collective-coverage tour planner.

Given a batch of ``ViewpointRequest`` objects, pick a minimum-cost
ordered subset of poses such that every req's target is covered by at
least one chosen pose. Solves the set-cover-with-TSP problem in one
shot: the objective is the Hamiltonian-path length from ``start_xy``
through the chosen subset, the constraint is "every req must be
covered."

Primary solver: OR-tools CP-SAT with ``add_circuit`` for the tour
structure and linear coverage constraints. Optimal for the scale we
operate at (5-15 reqs, ~60-180 candidates).

The solve is bounded in CP-SAT's deterministic time on one worker, never
by the wall clock, so the cover is a function of its input: a solve that
stops short of an optimality proof returns the same FEASIBLE cover on any
machine. ``summary["solver_status"]`` (OPTIMAL or FEASIBLE) rides in every
stop's ``pose_picker_diag`` into ``tour.json``.

Fallback: greedy weighted set-cover with insertion-cost tie-break.
Triggered when CP-SAT returns INFEASIBLE or no solution within its
deterministic-time budget, or when the ``ortools`` import
fails. Approximation factor is
``ln(n_reqs)`` for the cover; the tie-break uses the marginal
tour-length increase to keep the path tight.

"""

from __future__ import annotations

import logging
import math
from typing import Any, Sequence

from worlds.perception.viewpoint.base import CandidatePose, ViewpointRequest
from worlds.perception.viewpoint.orthographic import pick_viewpoint_set

log = logging.getLogger(__name__)


# CP-SAT works on integer objectives; we scale Euclidean distances to
# 1 mm resolution (multiply by 1000). The tour length is well below
# ~2^31, so int32 overflow is not a concern.
_SCALE_M_TO_MM = 1000


def plan_collective_tour(
    reqs: Sequence[ViewpointRequest],
    start_xy: tuple[float, float],
    req_keys: Sequence[str] | None = None,
    *,
    solver: str = "cp_sat",
    solver_deterministic_time: float = 5.0,
) -> tuple[list[CandidatePose], dict[str, Any]]:
    """Pick the ordered set of poses with minimum tour length whose
    union covers every req's target.

    Returns ``(ordered_candidates, summary_dict)``. The summary names
    the solver used, the pool size, the selected count, and any reqs
    the planner could not cover (the caller falls back to single-pose
    ``pick_viewpoint(req)`` for those).

    ``req_keys`` defaults to stringified indices ``["0", "1", ...]``
    so the caller can use them as stable identifiers for the planner's
    output diag.

    ``solver`` is ``"cp_sat"`` (CP-SAT primary, greedy fallback) or
    ``"greedy"`` (skip CP-SAT, use greedy only). The runner sets this
    via ``cfg.viewpoint_collective_solver``. ``solver_deterministic_time``
    bounds CP-SAT in its deterministic-time units (a work count, about a
    second each on a typical core), so the result never depends on the
    clock.
    """
    if not reqs:
        return [], {
            "solver": "noop",
            "n_reqs": 0,
            "n_candidates_pool": 0,
            "n_selected": 0,
            "fallback_singletons": [],
        }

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
    summary: dict[str, Any] = {
        "solver": solver,
        "n_reqs": len(reqs),
        "n_candidates_pool": len(pool),
        "n_selected": 0,
        "fallback_singletons": [],
    }

    if not pool:
        summary["solver_status"] = "EMPTY_POOL"
        summary["fallback_singletons"] = list(keys)
        log.warning("plan_collective_tour: empty candidate pool; n_reqs=%d", len(reqs))
        return [], summary

    # Reqs whose target has zero covering candidates are not coverable
    # by ANY pose in this pool. Drop them from the cover constraint;
    # the runner caller falls back to single-pose pick for each.
    uncoverable: list[str] = []
    coverable_keys: list[str] = []
    for k in keys:
        if any(k in cand.coverage for cand in pool):
            coverable_keys.append(k)
        else:
            uncoverable.append(k)
    summary["fallback_singletons"] = uncoverable

    selected: list[CandidatePose] = []
    cp_sat_status = "skipped"
    if coverable_keys and solver == "cp_sat":
        try:
            result = _solve_cp_sat(
                pool,
                coverable_keys,
                start_xy,
                deterministic_time=solver_deterministic_time,
            )
        except Exception:  # solver crash -> greedy fallback
            log.warning("plan_collective_tour: CP-SAT crashed", exc_info=True)
            result = None
        if result is not None:
            selected = result["selected"]
            cp_sat_status = result["status"]
            summary["solver_status"] = cp_sat_status
            summary["solver_objective_mm"] = result["objective"]

    if coverable_keys and not selected:
        # Greedy fallback (CP-SAT skipped, infeasible, or crashed)
        if solver == "cp_sat":
            log.info(
                "plan_collective_tour: CP-SAT did not return a solution "
                "(status=%s); falling back to greedy",
                cp_sat_status,
            )
        selected = _solve_greedy(pool, coverable_keys, start_xy)
        summary["solver_status"] = "greedy"
        summary["solver"] = "greedy"

    summary["n_selected"] = len(selected)
    log.info(
        "plan_collective_tour: solver=%s status=%s reqs=%d coverable=%d "
        "pool=%d selected=%d uncoverable=%d",
        summary["solver"],
        summary.get("solver_status"),
        len(reqs),
        len(coverable_keys),
        len(pool),
        len(selected),
        len(uncoverable),
    )
    return selected, summary


def _solve_cp_sat(
    pool: list[CandidatePose],
    req_keys: list[str],
    start_xy: tuple[float, float],
    *,
    deterministic_time: float,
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
    try:
        from ortools.sat.python import cp_model
    except ImportError:
        log.warning("plan_collective_tour: ortools not installed; CP-SAT unavailable")
        return None

    n_cands = len(pool)
    if n_cands == 0:
        return None

    model = cp_model.CpModel()
    x = [model.NewBoolVar(f"x_{c}") for c in range(n_cands)]

    # Coverage constraints.
    for r_key in req_keys:
        covering = [x[c] for c in range(n_cands) if r_key in pool[c].coverage]
        if not covering:
            # Should not reach here (caller filters uncoverable reqs out);
            # defensive check.
            return None
        model.Add(sum(covering) >= 1)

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
    solver.parameters.max_deterministic_time = float(deterministic_time)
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
        "objective": int(solver.ObjectiveValue()),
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
