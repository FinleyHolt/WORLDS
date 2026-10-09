"""The episode's row: the reached pose scored (Algorithm 1, line 18).

Success is the 20 m ring on the replay's final pose, as upstream
``gsamllavanav/evaluate.py`` scores it (:mod:`benchmarks.citynav.scoring`).
Every row is built by :func:`score_row`, so every method the seam runs lands
the same keys: a flown episode (:func:`finish_episode`), a pre-flight abort
(:func:`preflight_abort_rec`, §III-C) and a crash (:func:`crashed_rec`).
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
    detected_nodes: int = 0,
) -> dict:
    """The row: the scores of the reached pose (the track's last) and of
    ``pred_xy`` (the committed target), the track itself, and what the
    episode's calls spent."""
    final = track[-1]
    metrics = score_goal_prediction_citynav_native(
        final_pos_xy=final,
        pred_xy=pred_xy,
        target_xy=episode.target_xy,
        pos_trajectory=track,
        success_dist_m=cfg.success_radius_m,
    )
    metrics.update(steps_taken=int(steps_taken), detected_nodes=int(detected_nodes))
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
) -> dict:
    """Score the flown episode (every method's) at the replay's final pose;
    ``sr_pred`` scores the committed target, or that pose with no commit."""
    snap = state.belief_snapshot
    track = [(float(p[0]), float(p[1])) for p in state.visited_xy]
    committed = snap.confirmed_target_xy if snap is not None else None
    pred_xy = (float(committed[0]), float(committed[1])) if committed is not None else track[-1]
    return score_row(
        cfg=cfg, episode=episode, track=track, pred_xy=pred_xy, steps_taken=steps_taken,
        detected_nodes=sum(1 for n in state.graph.nodes.values() if n.provenance == "detected"),
    )


def preflight_abort_rec(
    *,
    cfg: RunConfig,
    episode: CityNavEpisode,
    reasoners_lost_to_transport: int,
) -> dict:
    """The row of an episode that aborted before takeoff: a scored failure
    at the start pose on every success key, even one starting within the
    ring. Its compile's costs ride on the row."""
    start = (float(episode.start_xy[0]), float(episode.start_xy[1]))
    rec = score_row(cfg=cfg, episode=episode, track=[start], pred_xy=start, steps_taken=0)
    rec["metrics"].update(dict.fromkeys((*_SUCCESS_KEYS, "OSR"), 0), spl_pos=0.0,
                          reasoners_lost_to_transport=reasoners_lost_to_transport)
    return rec


def crashed_rec(
    *,
    cfg: RunConfig,
    episode: CityNavEpisode,
    exc: BaseException,
    flown: list[tuple[float, float]],
) -> dict:
    """The row of an episode the method raised on: SR and SPL 0, no commit
    credited. OSR reads ``flown``, the replay's track if it ran (0 with
    nothing flown). The error and its traceback ride on the row."""
    start = (float(episode.start_xy[0]), float(episode.start_xy[1]))
    track = [(float(p[0]), float(p[1])) for p in flown] or [start]
    rec = score_row(cfg=cfg, episode=episode, track=track, pred_xy=track[-1],
                    steps_taken=max(0, len(flown) - 1))
    zeroed = (*_SUCCESS_KEYS, "OSR") if not flown else _SUCCESS_KEYS
    rec["metrics"].update(dict.fromkeys(zeroed, 0), spl_pos=0.0)
    rec["error"] = f"{type(exc).__name__}: {exc}"
    rec["traceback"] = "".join(traceback.format_exception(exc))
    return rec


def stamp_engine_costs(
    rec: dict, *, late_stop_results: int, perception, search_loop, state: EpisodeState,
    reasoners_lost_to_transport: int,
) -> dict:
    """The engine's own costs on its row: stop results the round deadline
    discarded, what the transport cost without failing the episode
    (Reasoners lost in the compile, SAHI tiles unanswered, Reasoner rounds
    ended without a ranking), the detected nodes after each fold, the
    frames segmented and Phase A's seconds."""
    rec["metrics"]["late_stop_results"] = late_stop_results
    rec["metrics"]["reasoners_lost_to_transport"] = reasoners_lost_to_transport
    rec["metrics"]["sam_tiles_failed"] = int(perception.sahi_tiles_failed)
    rec["metrics"]["stop_rounds_lost_to_transport"] = int(
        search_loop.state.stop_rounds_lost_to_transport
    )
    rec["metrics"]["detected_nodes_by_stop"] = list(state.detected_nodes_by_stop)
    rec["metrics"]["sam_frames"] = len(state.detected_nodes_by_stop)
    rec["metrics"]["perception_s"] = round(state.perception_s, 2)
    return rec
