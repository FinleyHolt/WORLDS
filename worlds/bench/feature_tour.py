"""Feature tour: the cursor over the synthesizer's ordered tour stops.

The disambiguating signal between candidate targets is obtained by
physically visiting each one. The tour is read from the synthesizer's
``compile/turn_NNNN/tour.json``; the compliant-parallel sweep drives the
cursor directly, capturing one nadir frame per stop.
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
    ``xy`` is the stop's world position in tile UTM frame; ``prob`` is the
    candidate prior (0.0 for anchor-only feature_ids).
    """

    fid: str
    xy: tuple[float, float]
    prob: float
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
        turn) and seeds the cursor with the synthesized stops. Each stop's
        ``aggregate_value`` carries through as ``prob`` so the dashboard
        and downstream scoring keep their value-by-stop attribution.
        Returns an empty tour if no tour artefact is on disk yet.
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
                fid = str(stop.get("candidate_fid") or stop.get("stop_id") or "?")
                try:
                    prob = float(stop.get("aggregate_value") or 0.0)
                except (TypeError, ValueError):
                    prob = 0.0
                viewpoints.append(
                    TourViewpoint(
                        fid=fid,
                        xy=(x, y),
                        prob=prob,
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
