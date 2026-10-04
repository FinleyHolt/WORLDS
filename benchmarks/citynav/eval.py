"""What counts as arriving, for this bench: the one scoring seam.

The metric math lives in :mod:`worlds.bench.eval` -- upstream CityNav's
``eval_goal_predictor``, reproduced key for key. This module is the seam every
writer of a scored row goes through, so the main merge, the zero-flight branch
and the pre-flight floor cannot drift onto different criteria.

``SR`` is the verdict. There is no second success key and no per-row flag to
reconcile: a reader that takes ``SR`` gets the number this bench is scored on.
The criterion is stamped as ``success_criterion`` and the point it was
measured from as ``scoring_basis``, so a stored row says which mask produced
it without anyone inferring it from coverage.
"""

from __future__ import annotations

from worlds.bench.eval import (  # noqa: F401  (re-export: one definition each)
    WorldBounds,
    aggregate,
    classify_referent,
    _path_length as path_length_m,
    score_goal_prediction_citynav_native,
    spl_pos_from_path,
)

#: Every flag a non-flight zeroes. SPL multiplies the success bit, so a zeroed
#: verdict zeroes it too.
_SUCCESS_FLAGS = (
    "SR",
    "OSR",
    "sr_pos_to_goal",
    "sr_pred_to_goal",
    "osr_pos_to_goal",
    "osr_pred_to_goal",
    "spl_pos",
)


def score_arrival(
    *,
    criterion: str,
    final_pos_xy: tuple[float, float],
    pred_xy: tuple[float, float],
    target_xy: tuple[float, float],
    pos_trajectory: list[tuple[float, float]] | None = None,
    pred_trajectory: list[tuple[float, float]] | None = None,
    success_dist_m: float = 20.0,
    flew: bool = True,
) -> dict:
    """One episode's metrics, under THIS bench's success mask.

    ``criterion`` comes from ``paths.SUCCESS_CRITERION``, read at CALL time so
    a later bench's rebind reaches it. ``"ring"`` is the only criterion this
    bench declares: ``SR`` is 1 within ``success_dist_m`` of the target point,
    measured from the drone's final replay pose.

    Criterion-neutral keys ride every row: ``NE``, ``ne_pos_to_goal``,
    ``ne_pred_to_goal``, ``min_dist_pos_to_target_m`` -- raw metres to the
    target centroid, no radius in the computation.

    ``flew=False`` is the honest zero for an episode that never took off:
    every success flag goes to 0 while the distances stay true. Passing it is
    how a caller says "no flight", instead of naming the flags itself.
    """
    if criterion != "ring":
        raise ValueError(f"unknown success criterion {criterion!r}")
    scores = score_goal_prediction_citynav_native(
        final_pos_xy=final_pos_xy,
        pred_xy=pred_xy,
        target_xy=target_xy,
        pos_trajectory=pos_trajectory,
        pred_trajectory=pred_trajectory,
        success_dist_m=success_dist_m,
    )
    scores["success_criterion"] = criterion
    scores.setdefault("scoring_basis", "final_pos_xy")
    if not flew:
        for key in _SUCCESS_FLAGS:
            if key in scores:
                scores[key] = 0
    return scores
