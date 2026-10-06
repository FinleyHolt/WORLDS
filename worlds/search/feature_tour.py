"""Feature tour: the cursor over the synthesizer's ordered tour stops.

The disambiguating signal between candidate targets is obtained by
physically visiting each one. The tour is read from the synthesizer's
``compile/turn_NNNN/tour.json``; an executor (the CityNav runner's
compliant-parallel sweep, a flight's harness) drives the cursor, capturing
one nadir frame per stop. :func:`apply_judge_extension` appends the stops a
Judge's ``request_second_pass`` names, so both executors extend a pass the
same way.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class TourViewpoint:
    """One waypoint on the feature tour.

    ``fid`` is the stop's id, unique within the tour (``stop_<NNN>``);
    ``xy`` is the stop's world position in tile UTM frame.
    """

    fid: str
    xy: tuple[float, float]
    # Per-stop geometric altitude (m AGL) baked by the tour synth.
    # ``None`` (a Judge's appended stop) holds the altitude the vehicle is
    # at when the stop is rendered; the sweep writes the rendered pose back,
    # so the Examiner's prep and the replay read the pose the frame came from.
    altitude_m: float | None = None
    # Per-stop drone heading (deg) the synth picked. ``None`` holds the
    # vehicle's heading, as the altitude does.
    heading_deg: float | None = None
    # What the stop asks, in tour.json's observation shape: each names the
    # object to look at and the ids of the leaf questions the Examiner
    # grades about it there.
    observations: tuple[dict, ...] = ()


@dataclass
class FeatureTour:
    """Mutable cursor over an ordered ``TourViewpoint`` list.

    ``cursor`` indexes the current viewpoint; the compliant-parallel
    sweep drives it directly.
    """

    viewpoints: list[TourViewpoint] = field(default_factory=list)
    cursor: int = 0

    def current(self) -> TourViewpoint | None:
        if 0 <= self.cursor < len(self.viewpoints):
            return self.viewpoints[self.cursor]
        return None

    @classmethod
    def empty(cls) -> "FeatureTour":
        return cls(viewpoints=[])

    @classmethod
    def from_tour_json(
        cls,
        workdir: Path | str | None,
        *,
        prefer_latest_turn: bool = True,
    ) -> "FeatureTour":
        """Build the cursor from the synthesizer's ``tour.json``.

        Reads ``<workdir>/compile/turn_NNNN/tour.json`` (latest non-empty
        turn) and seeds the cursor with the synthesized stops, each keyed
        by its ``stop_id``. Returns an empty tour if no tour artefact is on
        disk yet.
        """
        if not workdir:
            return cls.empty()
        workdir_path = Path(workdir)
        compile_dir = workdir_path / "compile"
        if not compile_dir.is_dir():
            return cls.empty()
        turn_dirs = sorted(compile_dir.glob("turn_*"))
        if not turn_dirs:
            return cls.empty()
        candidates = list(reversed(turn_dirs)) if prefer_latest_turn else turn_dirs
        for turn_dir in candidates:
            tour_path = turn_dir / "tour.json"
            if not tour_path.is_file():
                continue
            try:
                payload = json.loads(tour_path.read_text())
            except (OSError, json.JSONDecodeError) as exc:
                log.warning("feature_tour: %s unreadable: %s", tour_path, exc)
                continue
            stops = payload.get("stops") or []
            viewpoints: list[TourViewpoint] = []
            for stop in stops:
                if not isinstance(stop, dict):
                    continue
                pose = stop.get("pose") or {}
                x_raw = pose.get("x")
                y_raw = pose.get("y")
                if x_raw is None or y_raw is None:
                    continue
                try:
                    x = float(x_raw)
                    y = float(y_raw)
                except (TypeError, ValueError):
                    continue
                alt_raw = pose.get("alt_m")
                try:
                    alt_m: float | None = (
                        float(alt_raw) if alt_raw is not None else None
                    )
                except (TypeError, ValueError):
                    alt_m = None
                hdg_raw = pose.get("heading_deg")
                try:
                    heading_deg: float | None = (
                        float(hdg_raw) if hdg_raw is not None else None
                    )
                except (TypeError, ValueError):
                    heading_deg = None
                viewpoints.append(
                    TourViewpoint(
                        fid=str(stop.get("stop_id") or "?"),
                        xy=(x, y),
                        altitude_m=alt_m,
                        heading_deg=heading_deg,
                        observations=tuple(
                            o for o in stop.get("observations") or [] if isinstance(o, dict)
                        ),
                    )
                )
            if viewpoints:
                log.info(
                    "feature_tour: loaded %d viewpoints from %s",
                    len(viewpoints),
                    tour_path,
                )
                return cls(viewpoints=viewpoints)
        return cls.empty()


def apply_judge_extension(
    *,
    search_loop,
    feature_tour: FeatureTour,
    viewpoints: list,
    bounds_tuple: tuple[float, float, float, float],
    cell_size_m: float,
) -> tuple[float, float] | None:
    """Append judge ``request_second_pass`` revisit stops to the tour.

    The cross-reasoner judge emits ``viewpoints_to_revisit``, a list of
    dicts each naming a ``target_fid`` to fly back over. Each named
    feature is resolved to its world centroid on the search loop's
    runtime graph (the same ``cell_centre_xy`` projection the preflight
    tour uses) and appended to ``feature_tour.viewpoints`` as a fresh
    ``TourViewpoint`` that names no altitude or heading, so the stop
    inherits the held pose at flight time.

    An appended stop is examined like any other: it carries every question
    the tour asked about its object and the next ``stop_<NNN>`` id, so the
    per-Reasoner idempotency guard never takes a second pass over an
    object for the first. Over an object the tour asked nothing about, the
    stop carries one observation of the Judge's: its question id
    ``judge::<fid>`` and, as ``judge_asked``, the Judge's stated reason for
    the look (the viewpoint's ``rationale``), which the Examiner grades
    with the operator's instruction (``examination._examiner_job``).

    Returns the world xy of the last appended viewpoint, or ``None`` when
    no requested viewpoint resolved to a graph node (the caller then
    falls through to the post-loop forced commit).
    """
    if not viewpoints:
        return None

    from worlds.sws.spatial import cell_centre_xy

    rg = getattr(search_loop, "runtime_graph", None)
    if rg is None:
        state_obj = getattr(search_loop, "state", None)
        rg = getattr(state_obj, "runtime_graph", None)
    nodes = getattr(rg, "nodes", None)
    if not isinstance(nodes, dict):
        log.warning(
            "judge extension: runtime graph has no .nodes dict; no stops added"
        )
        return None

    added_xy: tuple[float, float] | None = None
    for vp in viewpoints:
        if not isinstance(vp, dict):
            continue
        fid_raw = vp.get("target_fid")
        if not isinstance(fid_raw, str) or not fid_raw.strip():
            continue
        fid = fid_raw.strip()
        node = nodes.get(fid)
        if node is None:
            log.info("judge extension: %s not in runtime graph, skipping", fid)
            continue
        centroid = getattr(node, "centroid", None)
        if not isinstance(centroid, (list, tuple)) or len(centroid) != 2:
            log.info("judge extension: %s has no centroid, skipping", fid)
            continue
        try:
            gr = float(centroid[0])
            gc = float(centroid[1])
        except (TypeError, ValueError):
            continue
        x, y = (float(v) for v in cell_centre_xy(gr, gc, bounds_tuple[:2], float(cell_size_m)))
        asked: dict[str, dict] = {}
        for stop in feature_tour.viewpoints:
            for obs in stop.observations:
                if obs.get("target_fid") == fid:
                    asked.setdefault(json.dumps(obs, sort_keys=True), obs)
        judges = {
            "target_fid": fid,
            "question_ids": [f"judge::{fid}"],
            "judge_asked": str(vp.get("rationale") or "").strip(),
        }
        feature_tour.viewpoints.append(
            TourViewpoint(
                fid=f"stop_{len(feature_tour.viewpoints):03d}",
                xy=(x, y),
                observations=tuple(asked.values()) or (judges,),
            )
        )
        added_xy = (x, y)

    return added_xy
