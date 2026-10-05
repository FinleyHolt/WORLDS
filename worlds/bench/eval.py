"""CityNav Goal-Predictor scoring.

Given the drone's final pose, the predicted target `(x, y)`, the
ground-truth target, and the flown trajectory, returns CityNav's canonical
metrics (NE / SR / OSR, plus Anderson SPL as ``spl_pos``).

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
      - oracle = the minimum distance over the whole trajectory, which
        upstream's ``run_episodes_batch`` opens with the start pose; so
        ``pos_trajectory`` starts at the episode's start pose

    Upstream ships **no SPL**; ``SPL`` is emitted as ``None`` with an
    ``eval_protocol`` stamp so it is quarantined, never a wrong number, and
    Anderson SPL rides as ``spl_pos``. The canonical ``NE``/``SR``/``OSR``
    keys mirror the ``pos_to_goal`` family; ``SR`` is the bit every reader
    scores.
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
    # :func:`spl_pos_from_path`).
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
        # Canonical mirrors of the pos_to_goal family: the keys the readers take.
        "NE": round(ne_pos, 2),
        "SR": sr_pos,
        "OSR": osr_pos,
        # Upstream ships no SPL: the byte-faithful key stays quarantined.
        "SPL": None,
    }


# --- Referent buckets -----------------------------------------------------------
#
# ``classify_referent`` buckets each referring expression from its surface
# words; the runner stamps the result onto every row as ``referent_bucket``,
# and ``run_report`` prints SR by bucket.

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
