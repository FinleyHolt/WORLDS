"""The episode's row: the reached pose scored (Algorithm 1, line 18).

Algorithm 1, line 18: *terminate at budget B; score reached pose*. Paper
§IV-A, "Trajectory scoring": recorded decisions are scored with a discrete
executor that replays every sensing stop, then the commitment leg; if the
budget expires during sensing or final navigation, the pose actually reached
is scored. Success is the 20 m ring on that pose, as upstream
``gsamllavanav/evaluate.py`` scores it (:mod:`benchmarks.citynav.scoring`).

Every row an episode lands is built by :func:`score_row`, so every method the seam
runs lands the same keys:

- :func:`finish_episode`: a flown episode, scored on the replay's final pose
  and its committed target; shared with the baselines;
- :func:`preflight_abort_rec`: an episode the pre-flight left no stop, a
  failure on every success key at the start pose (§III-C: if no plan is
  valid, the episode aborts before flight);
- :func:`crashed_rec`: an episode the method raised on, a scored zero
  carrying its traceback, never left out of the denominator.

:func:`stamp_engine_costs` adds the engine's own costs to its row.
"""

from __future__ import annotations

import traceback
from typing import TYPE_CHECKING

from benchmarks.citynav.scoring import score_goal_prediction_citynav_native
from worlds.llm.http import episode_usage as _episode_usage

if TYPE_CHECKING:
    from benchmarks.citynav.dataset import CityNavEpisode
    from benchmarks.citynav.run.config import RunConfig
    from benchmarks.citynav.run.episode_setup import EpisodeState

#: The success keys a failure the method earned before or without a flight
#: scores zero on.
_SUCCESS_KEYS = ("SR", "sr_pred")


def score_row(
    *,
    cfg: RunConfig,
    episode: CityNavEpisode,
    track: list[tuple[float, float]],
    pred_xy: tuple[float, float],
    steps_taken: int,
    compile_s: float,
    detected_nodes: int = 0,
    final_xy: tuple[float, float] | None = None,
) -> dict:
    """The row: the scores of the reached pose (the track's last, unless a
    vehicle names ``final_xy``) and of ``pred_xy`` (the committed target),
    the track itself, and what the episode's calls spent."""
    final = final_xy if final_xy is not None else track[-1]
    metrics = score_goal_prediction_citynav_native(
        final_pos_xy=final,
        pred_xy=pred_xy,
        target_xy=episode.target_xy,
        pos_trajectory=track,
        success_dist_m=cfg.success_radius_m,
    )
    metrics.update(
        steps_taken=int(steps_taken), compile_s=round(compile_s, 2), detected_nodes=int(detected_nodes),
    )
    return {
        "episode_id": episode.episode_id,
        "map_name": episode.map_name,
        "target_xy": list(episode.target_xy),
        "final_pos_xy": list(final),
        "visited_xy": [list(p) for p in track],
        "metrics": metrics,
        "llm_usage": _episode_usage(clear=True),
    }


def finish_episode(
    *,
    cfg: RunConfig,
    episode: CityNavEpisode,
    state: EpisodeState,
    steps_taken: int,
    compile_s: float,
) -> dict:
    """Score the flown episode and build its row.

    Shared by every method the seam runs: the replay pose, the commit, the
    ring, and the row keys are the harness's, so a baseline's row is the
    headline arm's row with a different policy behind it. The scored pose
    is the drone's at the end of the replay; ``sr_pred`` scores the
    committed target (``confirmed_target_xy``), or that pose when nothing
    was committed.
    """
    snap = state.belief_snapshot
    track = [(float(p[0]), float(p[1])) for p in state.visited_xy]
    committed = snap.confirmed_target_xy if snap is not None else None
    pred_xy = (float(committed[0]), float(committed[1])) if committed is not None else track[-1]
    return score_row(
        cfg=cfg, episode=episode, track=track, pred_xy=pred_xy, steps_taken=steps_taken,
        compile_s=compile_s,
        detected_nodes=sum(1 for n in state.graph.nodes.values() if n.provenance == "detected"),
    )


def preflight_abort_rec(
    *,
    cfg: RunConfig,
    episode: CityNavEpisode,
    compile_s: float,
    reasoners_lost_to_transport: int = 0,
) -> dict:
    """The row of an episode that aborted before takeoff: a scored failure
    at the start pose, on every success key (an episode that starts within
    the ring never flew and committed nothing). The compile the episode
    spent is on the row like any other's: its wall (``compile_s``), its
    tokens, and the Reasoners the transport lost in it."""
    start = (float(episode.start_xy[0]), float(episode.start_xy[1]))
    rec = score_row(cfg=cfg, episode=episode, track=[start], pred_xy=start, steps_taken=0,
               compile_s=compile_s)
    rec["metrics"].update(dict.fromkeys((*_SUCCESS_KEYS, "OSR"), 0), spl_pos=0.0,
                          reasoners_lost_to_transport=int(reasoners_lost_to_transport))
    return rec


def crashed_rec(
    *,
    cfg: RunConfig,
    episode: CityNavEpisode,
    exc: BaseException,
    flown: list[tuple[float, float]],
    wall_s: float,
) -> dict:
    """The row of an episode the method raised on: a scored failure.

    SR and SPL are 0, and no commit is credited. ``flown`` is the replay's
    track when the replay ran before the raise; OSR reads it, and with
    nothing flown the drone stands at its start and OSR is 0, as for a
    pre-flight abort. The error and its traceback ride on the row, beside
    the wall and the tokens spent until the raise.
    """
    start = (float(episode.start_xy[0]), float(episode.start_xy[1]))
    track = [(float(p[0]), float(p[1])) for p in flown] or [start]
    rec = score_row(cfg=cfg, episode=episode, track=track, pred_xy=track[-1],
               steps_taken=max(0, len(flown) - 1), compile_s=wall_s)
    zeroed = (*_SUCCESS_KEYS, "OSR") if not flown else _SUCCESS_KEYS
    rec["metrics"].update(dict.fromkeys(zeroed, 0), spl_pos=0.0)
    rec["error"] = f"{type(exc).__name__}: {exc}"
    rec["traceback"] = "".join(traceback.format_exception(exc))
    return rec


def stamp_engine_costs(
    rec: dict, *, late_stop_results: int, perception, search_loop,
    reasoners_lost_to_transport: int = 0,
) -> dict:
    """The engine's own costs on its row, beside the shared scores.

    ``late_stop_results``: stop results the round deadline discarded, the
    evidence the Judge never read, counted so a deadline-bound run is
    visible on its rows. What the transport cost without failing the
    episode: Reasoners the compile lost to it (the episode flew on fewer),
    SAHI tiles the segmenter could not answer (their objects are missing
    from the frame) and Reasoner rounds the serve's weather ended without a
    ranking.
    """
    rec["metrics"]["late_stop_results"] = late_stop_results
    rec["metrics"]["reasoners_lost_to_transport"] = int(reasoners_lost_to_transport)
    rec["metrics"]["sam_tiles_failed"] = int(getattr(perception, "sahi_tiles_failed", 0))
    rec["metrics"]["stop_rounds_lost_to_transport"] = int(
        search_loop.state.stop_rounds_lost_to_transport
    )
    return rec
