"""Adjudication: the Judge after each pass, and the extension it may ask for.

Algorithm 1, lines 11-15 (§III-C, "Adjudication (Judge)"). The Judge, its
extension counter and its fallback ladder are the search loop's
(``SearchLoop.judge_tour_end``; ``worlds/README.md`` §4, "The commit"). This
module is the sweep's side: reading the Judge's terminal
(:func:`judge_pass`), appending the stops it asked for
(:func:`extend_tour`), and, when the sweep ended with no commit, asking once
more after the replay (:func:`judge_after_replay`), so that commit leaves
the scored pose unchanged (§IV-A, "Trajectory scoring").
"""

from __future__ import annotations

import logging
import os
import time
from typing import TYPE_CHECKING

from worlds.search.feature_tour import apply_judge_extension
from worlds.search.reasoning.errors import is_transient_infra

if TYPE_CHECKING:
    from benchmarks.citynav.dataset import CityNavEpisode
    from benchmarks.citynav.run.block import BlockAssets
    from benchmarks.citynav.run.episode_setup import EpisodeState
    from worlds.search.feature_tour import FeatureTour

log = logging.getLogger(__name__)

#: The ``commit_path`` of an episode whose post-replay Judge the transport
#: lost: in the ladder's ``<reason>:<tier>`` form, no tier committed.
COMMIT_PATH_JUDGE_LOST_TO_TRANSPORT = "judge_lost_to_transport:none"


def judge_pass(
    *,
    search_loop,
    state: EpisodeState,
    episode: CityNavEpisode,
    workdir: str,
    pass_idx: int,
) -> dict | None:
    """Algorithm 1, lines 11-13: the Judge at the end of a pass. Returns its
    decision when it requests another pass, else ``None`` (a commit, on
    ``state.belief_snapshot``; or nothing, left to :func:`judge_after_replay`).
    """
    phase_d_t0 = time.perf_counter()
    decision = search_loop.judge_tour_end(
        operator_intel=episode.description,
        workdir=workdir,
    )
    phase_d_s = time.perf_counter() - phase_d_t0

    if decision is None:
        log.warning(
            "judge pass=%d: judge_tour_end returned "
            "None (%.1fs); falling through to post-loop forced commit",
            pass_idx,
            phase_d_s,
        )
        return None

    terminal = str(decision.get("terminal") or "").strip()
    if terminal in ("submit_final_target", "already_committed"):
        state.belief_snapshot = search_loop.snapshot()
        snap_force = state.belief_snapshot
        if snap_force is not None and snap_force.confirmed_target_xy is not None:
            log.info(
                "judge pass=%d commit (%s): fid=%s "
                "centroid=%s (%.1fs)",
                pass_idx,
                terminal,
                snap_force.locked_detection_id,
                snap_force.confirmed_target_xy,
                phase_d_s,
            )
        else:
            log.warning(
                "judge pass=%d: %s returned but "
                "confirmed_target_xy is unset (%.1fs)",
                pass_idx,
                terminal,
                phase_d_s,
            )
        return None

    if terminal != "request_second_pass":
        log.warning(
            "judge pass=%d: unrecognised terminal %r; "
            "falling through to post-loop forced commit",
            pass_idx,
            terminal,
        )
        return None
    return decision


def extend_tour(
    *,
    search_loop,
    feature_tour: FeatureTour,
    assets: BlockAssets,
    decision: dict,
    pass_idx: int,
) -> int:
    """Algorithm 1, line 14: append a stop over each object the Judge asked
    to see again (``apply_judge_extension``). Returns the tour cursor of the
    first appended stop, where the next pass starts."""
    pre_ext_len = len(feature_tour.viewpoints)
    apply_judge_extension(
        search_loop=search_loop,
        feature_tour=feature_tour,
        viewpoints=decision.get("viewpoints_to_revisit") or [],
        bounds_tuple=(float(assets.bounds.x_min), float(assets.bounds.y_min),
                      float(assets.bounds.x_max), float(assets.bounds.y_max)),
        cell_size_m=float(assets.cell_size_m),
    )
    log.info(
        "judge pass=%d: request_second_pass added %d viewpoints "
        "(tour now %d total)",
        pass_idx,
        len(feature_tour.viewpoints) - pre_ext_len,
        len(feature_tour.viewpoints),
    )
    return pre_ext_len


def judge_after_replay(*, search_loop, state: EpisodeState) -> str | None:
    """Algorithm 1, line 15, when the sweep committed nothing: the Judge once
    more, its extensions spent. Returns ``None``, or
    :data:`COMMIT_PATH_JUDGE_LOST_TO_TRANSPORT` when the transport lost the
    call: the pose is already scored, so the episode scores with nothing
    committed rather than re-queueing."""
    if state.belief_snapshot is not None and state.belief_snapshot.confirmed_target_xy is not None:
        return None
    search_loop.spend_judge_extensions()
    try:
        decision = search_loop.judge_tour_end(
            operator_intel="",
            workdir=os.environ["SEARCH_COMPILE_WORKDIR"],
        )
    except Exception as exc:  # classified: only the transport's is absorbed
        if not is_transient_infra(exc):
            raise
        log.warning(
            "post-loop Judge lost to the transport after the replay; the episode "
            "is scored on the pose the replay reached, nothing committed: %s",
            exc,
            exc_info=True,
        )
        return COMMIT_PATH_JUDGE_LOST_TO_TRANSPORT
    state.belief_snapshot = search_loop.snapshot()
    if decision is not None and state.belief_snapshot.confirmed_target_xy is not None:
        log.info(
            "post-loop forced choice: fid=%s centroid=%s pose_at_stop=%s",
            state.belief_snapshot.locked_detection_id,
            state.belief_snapshot.confirmed_target_xy,
            state.pose_xy,
        )
    return None
