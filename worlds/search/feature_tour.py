"""Feature tour: the cursor over the synthesizer's ordered tour stops.

The tour is read from the synthesizer's ``compile/turn_NNNN/tour.json``; an
executor (the CityNav runner's pass sweep, a flight's harness) drives the
cursor, capturing one nadir frame per stop. :func:`apply_judge_extension` appends the stops a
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
    # Altitude (m AGL) the tour synth picked; ``None`` (a Judge's appended
    # stop) holds the vehicle's altitude when the stop is flown.
    altitude_m: float | None = None
    # Per-stop drone heading (deg) the synth picked. ``None`` holds the
    # vehicle's heading, as the altitude does.
    heading_deg: float | None = None
    # tour.json's observations: an object and the leaf question ids asked of it.
    observations: tuple[dict, ...] = ()


@dataclass
class FeatureTour:
    """Mutable cursor over an ordered ``TourViewpoint`` list."""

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
    def from_tour_json(cls, workdir: Path | str, turn: int | None = None) -> "FeatureTour":
        """The stops of ``<workdir>/compile/turn_NNNN/tour.json``, that
        ``turn``'s or else the latest one with stops; empty when none has."""
        compile_dir = Path(workdir) / "compile"
        turn_dirs = (
            sorted(compile_dir.glob("turn_*"), reverse=True)
            if turn is None
            else [compile_dir / f"turn_{turn:04d}"]
        )
        for turn_dir in turn_dirs:
            tour_path = turn_dir / "tour.json"
            if not tour_path.is_file():
                continue
            stops = json.loads(tour_path.read_text())["stops"]
            if stops:
                log.info("feature_tour: loaded %d viewpoints from %s", len(stops), tour_path)
                return cls(viewpoints=[
                    TourViewpoint(
                        fid=stop["stop_id"],
                        xy=(stop["pose"]["x"], stop["pose"]["y"]),
                        altitude_m=stop["pose"]["alt_m"],
                        heading_deg=stop["pose"]["heading_deg"],
                        observations=tuple(stop["observations"]),
                    )
                    for stop in stops
                ])
        return cls.empty()


def apply_judge_extension(
    *,
    search_loop,
    feature_tour: FeatureTour,
    viewpoints: list,
    bounds_tuple: tuple[float, float, float, float],
    cell_size_m: float,
) -> None:
    """Append a stop over each object a Judge's ``request_second_pass``
    names (``viewpoints_to_revisit``), at its centroid, with no altitude or
    heading so it holds the flown pose.

    The stop carries every observation the tour made of its object; over an
    object the tour asked nothing about, one observation of the Judge's:
    question id ``judge::<fid>`` and, as ``judge_asked``, the Judge's
    ``rationale``, which the Examiner grades (``examination._examiner_job``).
    """
    from worlds.sws.spatial import cell_centre_xy

    nodes = search_loop.runtime_graph.nodes
    for vp in viewpoints:
        fid = vp["target_fid"].strip()
        gr, gc = nodes[fid].centroid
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
