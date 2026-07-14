"""CityNav Goal-Predictor scoring.

Given a predicted target `(x, y)`, the ground-truth target, the episode
start, and the agent's trajectory, returns CityNav's canonical metrics
(NE / SR / OSR / SPL).

Coordinate convention:
  world XYZ with Z=up, metric
  grid[row, col]: row index varies with Y (north), col index varies with X (east)
  cell at (row, col) centres on world (x, y) where
    x = x_min + (col + 0.5) * cell_size_m
    y = y_min + (row + 0.5) * cell_size_m
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class WorldBounds:
    """Axis-aligned world extent for the tile, metres."""

    x_min: float
    y_min: float
    x_max: float
    y_max: float

    @property
    def width_m(self) -> float:
        return self.x_max - self.x_min

    @property
    def height_m(self) -> float:
        return self.y_max - self.y_min






def _segment_point_distance(
    a: tuple[float, float], b: tuple[float, float], p: tuple[float, float]
) -> float:
    """Shortest distance from point p to line segment ab, metres."""
    ax, ay = a
    bx, by = b
    px, py = p
    abx, aby = bx - ax, by - ay
    denom = abx * abx + aby * aby
    if denom == 0.0:
        return float(np.hypot(px - ax, py - ay))
    t = ((px - ax) * abx + (py - ay) * aby) / denom
    t = max(0.0, min(1.0, t))
    cx, cy = ax + t * abx, ay + t * aby
    return float(np.hypot(px - cx, py - cy))


def _path_length(path: list[tuple[float, float]] | None) -> float:
    """Sum of Euclidean distances along a pose sequence."""
    if not path or len(path) < 2:
        return 0.0
    pts = np.asarray(path, dtype=np.float64)
    deltas = np.diff(pts, axis=0)
    return float(np.linalg.norm(deltas, axis=1).sum())


def spl_pos_from_path(
    target_xy: tuple[float, float],
    pos_trajectory: list[tuple[float, float]] | None,
    sr_pos: int,
) -> float | None:
    """Anderson SPL over the executed flight path (the CityNav-comparable value).

    ``SPL = sr_pos * L_opt / max(L_opt, L_agent)`` with ``L_opt`` the
    straight-line distance from the first flown pose to the target (the
    shortest path in obstacle-free aerial space) and ``L_agent`` the length of
    the flown xy path. Requires a real trajectory (>=2 poses); returns ``None``
    otherwise so a degenerate single-pose record never fabricates SPL = SR.

    This is the single source of truth for SPL: the live native scorer calls it,
    and offline analysis backfills SPL through it from any record that stores the
    executed pos trajectory but not a precomputed SPL.
    """
    if not pos_trajectory or len(pos_trajectory) < 2:
        return None
    pts = [tuple(p) for p in pos_trajectory]
    l_opt = float(np.hypot(pts[0][0] - target_xy[0], pts[0][1] - target_xy[1]))
    l_agent = _path_length(pts)
    if l_opt > 0.0 and l_agent > 0.0:
        return round(float(sr_pos * l_opt / max(l_opt, l_agent)), 4)
    return float(sr_pos)


def score_goal_prediction(
    pred_xy: tuple[float, float],
    target_xy: tuple[float, float],
    start_xy: tuple[float, float],
    success_radius_m: float = 20.0,
    agent_trajectory: list[tuple[float, float]] | None = None,
    demo_trajectory: list[tuple[float, float]] | None = None,
) -> dict:
    """Score one CityNav episode in the canonical protocol (Anderson SPL).

    Returns:
        NE                  Navigation error at FINAL pose, m
        SR                  1 if NE <= success_radius_m, else 0
        OSR                 1 if ANY pose on agent_trajectory is within
                            success_radius_m of the true target (oracle
                            success rate, trajectory-based per CityNav
                            eval.py). Falls back to the start->pred
                            straight-line check when agent_trajectory is
                            not supplied.
        SPL                 SR * L_demo / max(L_demo, L_agent), with both
                            lengths summed along the pose sequences.
                            Falls back to the start->target approximation
                            when demo_trajectory is not supplied.
    """
    ne = float(np.hypot(pred_xy[0] - target_xy[0], pred_xy[1] - target_xy[1]))
    sr = 1 if ne <= success_radius_m else 0

    l_demo = _path_length(demo_trajectory)
    l_agent = _path_length(agent_trajectory)
    if l_demo > 0 and l_agent > 0:
        spl = float(sr * l_demo / max(l_demo, l_agent))
    else:
        # Fires when path lengths are unavailable (no demo or agent
        # trajectory): fall back to the start->target straight-line ratio.
        d_opt = float(np.hypot(target_xy[0] - start_xy[0], target_xy[1] - start_xy[1]))
        d_travel = float(np.hypot(pred_xy[0] - start_xy[0], pred_xy[1] - start_xy[1]))
        spl = float(sr * d_opt / max(d_opt, d_travel, 1e-6)) if d_opt > 0 else float(sr)

    if agent_trajectory and len(agent_trajectory) >= 1:
        # CityNav OSR: fraction of episodes where ANY pose the agent
        # occupied (along the executed trajectory OR at the final
        # commit) came within R of the target. The runtime's
        # ``visited_xy`` field captures flight poses only; in teleport
        # mode the commit pose (``pred_xy``) is the post-tour landing
        # site and is NOT in ``visited_xy``. Appending it here keeps
        # the invariant OSR >= SR: any episode that scores SR=1 by
        # virtue of pred_xy being within R must also have OSR=1.
        pts = np.asarray(list(agent_trajectory) + [pred_xy], dtype=np.float64)
        dx = pts[:, 0] - target_xy[0]
        dy = pts[:, 1] - target_xy[1]
        closest = float(np.min(np.hypot(dx, dy)))
        osr = 1 if closest <= success_radius_m else 0
    else:
        # Fires when no agent_trajectory is supplied: fall back to the
        # start->pred segment-to-target distance.
        osr_dist = _segment_point_distance(start_xy, pred_xy, target_xy)
        osr = 1 if osr_dist <= success_radius_m else 0

    return {
        "NE": round(ne, 2),
        "SR": sr,
        "OSR": osr,
        "SPL": round(spl, 4),
        "d_start_to_target_m": round(
            float(np.hypot(target_xy[0] - start_xy[0], target_xy[1] - start_xy[1])), 2
        ),
        "d_start_to_pred_m": round(
            float(np.hypot(pred_xy[0] - start_xy[0], pred_xy[1] - start_xy[1])), 2
        ),
        "agent_path_length_m": round(l_agent, 2),
        "demo_path_length_m": round(l_demo, 2),
    }


def score_goal_prediction_citynav_native(
    *,
    final_pos_xy: tuple[float, float],
    pred_xy: tuple[float, float],
    target_xy: tuple[float, float],
    pos_trajectory: list[tuple[float, float]] | None = None,
    pred_trajectory: list[tuple[float, float]] | None = None,
    success_dist_m: float = 20.0,
) -> dict:
    """Score one episode exactly as upstream ``gsamllavanav/evaluate.py``.

    Upstream ``eval_goal_predictor`` computes four metric families, all
    **2D** (``Point2D.dist_to`` over (x, y) only; the paper says
    "spherical" but the shipped code is strictly 2D, so a faithful
    reproduction matches the code):

      - ``*_pos_to_goal``: final agent pose vs target
      - ``*_pred_to_goal``: final predicted goal vs target
      - oracle = the minimum distance over the whole trajectory

    Upstream ships **no SPL**; ``spl`` is emitted as ``None`` with an
    ``eval_protocol`` stamp so it is quarantined, never a wrong number.
    The canonical ``NE``/``SR``/``OSR`` keys mirror the ``pos_to_goal``
    family so :func:`aggregate` produces a comparable summary.
    """

    def _d(a: tuple[float, float], b: tuple[float, float]) -> float:
        return float(np.hypot(a[0] - b[0], a[1] - b[1]))

    ne_pos = _d(final_pos_xy, target_xy)
    ne_pred = _d(pred_xy, target_xy)
    pos_traj = list(pos_trajectory) if pos_trajectory else [final_pos_xy]
    pred_traj = list(pred_trajectory) if pred_trajectory else [pred_xy]
    or_pos = min(_d(p, target_xy) for p in pos_traj)
    or_pred = min(_d(p, target_xy) for p in pred_traj)
    sr_pos = 1 if ne_pos <= success_dist_m else 0
    sr_pred = 1 if ne_pred <= success_dist_m else 0
    osr_pos = 1 if or_pos <= success_dist_m else 0
    osr_pred = 1 if or_pred <= success_dist_m else 0

    # SPL (Anderson) over the executed flight path. Upstream's cropclient
    # ships no SPL, so the byte-faithful ``SPL`` key stays ``None``; the
    # comparable Anderson value the CityNav paper and follow-ups report is
    # emitted under a separate, explicitly-named ``spl_pos`` key (see
    # :func:`spl_pos_from_path`, the single source of truth offline analysis
    # also backfills through).
    spl_pos = spl_pos_from_path(target_xy, pos_traj, sr_pos)

    return {
        "eval_protocol": "citynav_native_upstream_2406.14240",
        "ne_pos_to_goal": round(ne_pos, 2),
        "ne_pred_to_goal": round(ne_pred, 2),
        "sr_pos_to_goal": sr_pos,
        "sr_pred_to_goal": sr_pred,
        "osr_pos_to_goal": osr_pos,
        "osr_pred_to_goal": osr_pred,
        "min_dist_pos_to_target_m": round(or_pos, 2),
        # Anderson SPL over the flown path (comparable to the CityNav paper).
        "spl_pos": spl_pos,
        # Canonical mirrors (pos_to_goal family) so aggregate() summarises.
        "NE": round(ne_pos, 2),
        "SR": sr_pos,
        "OSR": osr_pos,
        # Upstream ships no SPL: the byte-faithful key stays quarantined.
        "SPL": None,
    }


def _aggregate_flat(per_episode: list[dict]) -> dict:
    """Macro-average episode-level metrics into a single summary dict."""
    if not per_episode:
        return {"n_episodes": 0}
    n = len(per_episode)
    keys_mean = [
        "NE",
        "SR",
        "OSR",
        "SPL",
        "spl_pos",
        "ne_pos_to_goal",
        "ne_pred_to_goal",
        "sr_pos_to_goal",
        "sr_pred_to_goal",
        "osr_pos_to_goal",
        "osr_pred_to_goal",
        "min_dist_pos_to_target_m",
    ]
    out: dict = {"n_episodes": n}
    for k in keys_mean:
        # Skip absent keys and quarantined ``None`` values (upstream
        # citynav_native SPL) so a null never poisons the mean.
        vals = [r[k] for r in per_episode if r.get(k) is not None]
        if vals:
            out[k] = round(float(np.mean(vals)), 4)
    # CityNav reports SR/OSR/SPL as percentages.
    for k in (
        "SR",
        "OSR",
        "SPL",
        "spl_pos",
        "sr_pos_to_goal",
        "sr_pred_to_goal",
        "osr_pos_to_goal",
        "osr_pred_to_goal",
    ):
        if k in out:
            out[k + "_pct"] = round(out[k] * 100.0, 2)
    return out


# --- Referent subset slicing (the car-vs-building headline ablation) ---------
#
# Splitting SR by referent type is the headline ablation for the runtime-graph
# contribution, so ``aggregate`` reports a per-subset breakdown alongside the
# macro-average. ``classify_referent`` buckets each referring expression from
# its surface words; the runner stamps the result onto every episode record as
# ``referent_bucket`` before scoring.

_CAR_PAT = re.compile(
    r"\b(car|cars|vehicle|truck|van|bus|taxi|suv|sedan|lorry)\b",
    re.IGNORECASE,
)
_BUILDING_PAT = re.compile(
    r"\b(building|buildings|tower|church|cathedral|hall|museum|hotel|shop|store|library)\b",
    re.IGNORECASE,
)


def classify_referent(description: str) -> str:
    """Return 'car', 'building', or 'other' based on the referring expression."""
    if _CAR_PAT.search(description):
        return "car"
    if _BUILDING_PAT.search(description):
        return "building"
    return "other"


def aggregate(per_episode: list[dict]) -> dict:
    """Macro-average plus per-referent-subset aggregates.

    This is the summary the ``worlds-bench`` CLI reports: the flat
    macro-average over all episodes, with a ``by_referent`` map holding the
    same summary computed on each ``referent_bucket`` subset.
    """
    overall = _aggregate_flat(per_episode)
    buckets: dict[str, list[dict]] = {"car": [], "building": [], "other": []}
    for row in per_episode:
        bucket = row.get("referent_bucket", "other")
        buckets.setdefault(bucket, []).append(row)
    by_referent: dict[str, dict] = {}
    for name, rows in buckets.items():
        if rows:
            by_referent[name] = _aggregate_flat(rows)
    overall["by_referent"] = by_referent
    return overall
