"""CityNav Goal-Predictor scoring.

Given the drone's final pose, the predicted target `(x, y)`, the
ground-truth target, and the flown trajectory, returns CityNav's canonical
metrics (NE / SR / OSR), the commit's own success (``sr_pred``), and Anderson
SPL as ``spl_pos``.

Coordinate convention:
  world XYZ with Z=up, metric
  grid[row, col]: row index varies with Y (north), col index varies with X (east)
  cell at (row, col) centres on world (x, y) where
    x = x_min + (col + 0.5) * cell_size_m
    y = y_min + (row + 0.5) * cell_size_m
"""

from __future__ import annotations

import numpy as np


def _path_length(path: list[tuple[float, float]] | None) -> float:
    """Sum of Euclidean distances along a pose sequence."""
    if not path or len(path) < 2:
        return 0.0
    pts = np.asarray(path, dtype=np.float64)
    deltas = np.diff(pts, axis=0)
    return float(np.linalg.norm(deltas, axis=1).sum())


def spl_pos_from_path(
    target_xy: tuple[float, float],
    pos_trajectory: list[tuple[float, float]],
    sr_pos: int,
) -> float:
    """Anderson SPL over the executed flight path (the CityNav-comparable value).

    ``SPL = sr_pos * L_opt / max(L_opt, L_agent)`` (Anderson et al. 2018;
    upstream CityNav ships no SPL) with ``L_opt`` the straight-line distance
    from the trajectory's first pose, the episode's start, to the target (the
    shortest path in obstacle-free aerial space) and ``L_agent`` the length of
    the flown xy path. A drone that never moves has ``L_agent = 0`` and scores
    its SR, so every scored episode carries a value.

    The one definition of SPL: every scored row's ``spl_pos`` comes from here.
    """
    pts = [tuple(p) for p in pos_trajectory]
    l_opt = float(np.hypot(pts[0][0] - target_xy[0], pts[0][1] - target_xy[1]))
    l_agent = _path_length(pts)
    if l_agent == 0.0:
        return float(sr_pos)
    return round(float(sr_pos * l_opt / max(l_opt, l_agent)), 4)


def score_goal_prediction_citynav_native(
    *,
    final_pos_xy: tuple[float, float],
    pred_xy: tuple[float, float],
    target_xy: tuple[float, float],
    pos_trajectory: list[tuple[float, float]] | None = None,
    success_dist_m: float = 20.0,
) -> dict:
    """Score one episode as upstream ``gsamllavanav/evaluate.py`` does.

    Upstream's metrics are **2D** (``Point2D.dist_to`` over (x, y) only):

      - ``NE``, ``SR``: the final agent pose against the target (upstream's
        ``pos_to_goal`` family); ``SR`` is the bit every reader scores;
      - ``OSR``: the minimum distance over the whole trajectory, which
        upstream's ``run_episodes_batch`` opens with the start pose; so
        ``pos_trajectory`` starts at the episode's start pose;
      - ``sr_pred``: the predicted goal (the commit) against the target
        (upstream's ``pred_to_goal``), the selection's own correctness
        whatever pose the budget left the drone at.

    Upstream ships no SPL; Anderson SPL over the flown path rides as
    ``spl_pos`` (:func:`spl_pos_from_path`).
    """

    def _d(a: tuple[float, float], b: tuple[float, float]) -> float:
        return float(np.hypot(a[0] - b[0], a[1] - b[1]))

    ne_pos = _d(final_pos_xy, target_xy)
    pos_traj = list(pos_trajectory) if pos_trajectory else [final_pos_xy]
    sr_pos = 1 if ne_pos <= success_dist_m else 0
    return {
        "NE": round(ne_pos, 2),
        "SR": sr_pos,
        "OSR": 1 if min(_d(p, target_xy) for p in pos_traj) <= success_dist_m else 0,
        "sr_pred": 1 if _d(pred_xy, target_xy) <= success_dist_m else 0,
        "spl_pos": spl_pos_from_path(target_xy, pos_traj, sr_pos),
    }
