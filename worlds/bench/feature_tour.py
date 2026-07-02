"""Feature-tour planner: walk an ordered list of preflight-named features.

The disambiguating signal between candidate targets is obtained by
physically visiting each one. Built from preflight-compile artefacts:

* ``compile/turn_0000/candidates.json`` — ranked ``cityref_<id>``
  candidate targets with their per-id priors.
* ``compile/turn_0000/finalized/h*.json`` — per-reasoner
  ``program.layers``; the ``source`` strings reference the prebake
  feature_ids each reasoner bound to anchors.

The tour visits each referenced ``cityref_*`` feature in
nearest-to-start order (ties broken by descending candidate prob). The
compliant-parallel sweep drives the cursor directly, capturing one
nadir frame per stop.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from worlds.search.parse_compile.catalogue import grid_to_world_xy
from worlds.search.parse_compile.gate import _parse_ids_token

log = logging.getLogger(__name__)


_CITYREF_RE = re.compile(r"^cityref_[0-9]+(?:_[0-9]+)?$")


@dataclass(frozen=True)
class TourViewpoint:
    """One waypoint on the feature tour.

    ``fid`` is the prebake feature the viewpoint sits over; ``xy`` is
    that feature's world centroid in tile UTM frame; ``prob`` is the
    candidate prior (0.0 for anchor-only feature_ids).
    """

    fid: str
    xy: tuple[float, float]
    prob: float
    # Per-stop geometric altitude (m AGL) baked by the tour synth.
    # ``None`` falls back to ``cfg.altitude_m`` at flight time; a finite
    # value is teleported / snapped directly so each stop honours the
    # synth's FOV-fit pick (top_down) or pitch-band-centred pick (side).
    altitude_m: float | None = None
    # Per-stop drone heading (deg) the synth picked. ``None`` falls back
    # to the transit-bearing heading.
    heading_deg: float | None = None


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

    def remaining_xy(self) -> list[tuple[float, float]]:
        if self.cursor >= len(self.viewpoints):
            return []
        return [vp.xy for vp in self.viewpoints[self.cursor :]]

    @classmethod
    def empty(cls) -> "FeatureTour":
        return cls(viewpoints=[])

    def replace_viewpoints(
        self,
        new_viewpoints: list["TourViewpoint"],
        *,
        cursor: int | None = None,
    ) -> None:
        """Splice a new tail onto the tour at ``cursor`` (default: ``self.cursor``).

        ``self.viewpoints[: cursor + 1]`` stays byte-identical; the tail
        is replaced with ``new_viewpoints``. Dwell counters reset
        because the tail just changed under the executor's feet.
        """
        c = self.cursor if cursor is None else int(cursor)
        if c < 0:
            prefix: list[TourViewpoint] = []
        else:
            prefix = list(self.viewpoints[: c + 1])
        self.viewpoints = prefix + list(new_viewpoints)
        log.info(
            "feature_tour: tail replaced (cursor=%d, prefix=%d, new_tail=%d)",
            c,
            len(prefix),
            len(new_viewpoints),
        )

    def abandon_tour(self) -> None:
        """Drop every viewpoint after ``self.cursor``.

        After this call ``remaining_xy()`` returns an empty list; the
        runtime then holds pose and the tour-end judge owns the
        commit.
        """
        if self.cursor < 0:
            self.viewpoints = []
        else:
            self.viewpoints = list(self.viewpoints[: self.cursor + 1])
        log.info(
            "feature_tour: tour abandoned at cursor=%d (kept %d stops)",
            self.cursor,
            len(self.viewpoints),
        )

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

    @classmethod
    def from_workdir(
        cls,
        workdir: Path | str | None,
        *,
        runtime_graph: object,
        bounds: Any,
        cell_size_m: float,
        start_xy: tuple[float, float],
        dedup_radius_m: float,
    ) -> "FeatureTour":
        """Build the tour from preflight-compile artefacts under ``workdir``.

        Returns an empty tour if ``workdir`` is missing,
        ``compile/turn_0000/`` is absent, or no referenced ``cityref_*``
        feature resolves to a runtime-graph node. The runner then holds
        pose and the tour-end judge owns the commit.
        """
        if not workdir:
            return cls.empty()
        workdir_path = Path(workdir)
        turn_dir = workdir_path / "compile" / "turn_0000"
        if not turn_dir.is_dir():
            log.info("feature_tour: %s missing, falling back", turn_dir)
            return cls.empty()

        prob_by_fid: dict[str, float] = {}
        candidates_path = turn_dir / "candidates.json"
        if candidates_path.is_file():
            try:
                payload = json.loads(candidates_path.read_text())
            except (OSError, json.JSONDecodeError) as exc:
                log.warning("feature_tour: candidates.json unreadable: %s", exc)
                payload = None
            if isinstance(payload, dict):
                for row in payload.get("candidates") or []:
                    if not isinstance(row, dict):
                        continue
                    mid = str(row.get("mask_id") or "")
                    if not _CITYREF_RE.match(mid):
                        continue
                    try:
                        prob = float(row.get("prob") or 0.0)
                    except (TypeError, ValueError):
                        prob = 0.0
                    # Keep the highest prob if the same fid appears twice.
                    if prob > prob_by_fid.get(mid, -1.0):
                        prob_by_fid[mid] = prob

        anchor_fids: set[str] = set()
        finalized_dir = turn_dir / "finalized"
        if finalized_dir.is_dir():
            for h_path in sorted(finalized_dir.glob("r*.json")):
                try:
                    h_payload = json.loads(h_path.read_text())
                except (OSError, json.JSONDecodeError) as exc:
                    log.warning("feature_tour: %s unreadable: %s", h_path.name, exc)
                    continue
                program = (
                    h_payload.get("program") if isinstance(h_payload, dict) else None
                )
                if not isinstance(program, dict):
                    continue
                for layer in program.get("layers") or []:
                    if not isinstance(layer, dict):
                        continue
                    source = layer.get("source")
                    if not isinstance(source, str):
                        continue
                    if not source.startswith("features:ids="):
                        continue
                    try:
                        ids = _parse_ids_token(source)
                    except ValueError:
                        continue
                    for fid in ids:
                        if _CITYREF_RE.match(fid):
                            anchor_fids.add(fid)

        all_fids: set[str] = set(prob_by_fid.keys()) | anchor_fids
        if not all_fids:
            log.info("feature_tour: no cityref feature_ids resolved, falling back")
            return cls.empty()

        nodes = getattr(runtime_graph, "nodes", None)
        if not isinstance(nodes, dict):
            log.warning(
                "feature_tour: runtime_graph has no .nodes dict; returning empty tour"
            )
            return cls.empty()
        bounds_tuple = (
            float(bounds.x_min),
            float(bounds.y_min),
            float(bounds.x_max),
            float(bounds.y_max),
        )

        unordered: list[TourViewpoint] = []
        for fid in sorted(all_fids):
            node = nodes.get(fid)
            if node is None:
                log.info("feature_tour: %s not in runtime_graph, skipping", fid)
                continue
            centroid = getattr(node, "centroid", None)
            if not isinstance(centroid, (list, tuple)) or len(centroid) != 2:
                log.info(
                    "feature_tour: %s has no centroid on the runtime graph",
                    fid,
                )
                continue
            gr = float(centroid[0])
            gc = float(centroid[1])
            x, y = grid_to_world_xy(gr, gc, bounds_tuple, float(cell_size_m))
            unordered.append(
                TourViewpoint(
                    fid=fid,
                    xy=(x, y),
                    prob=float(prob_by_fid.get(fid, 0.0)),
                )
            )

        if not unordered:
            log.info("feature_tour: no resolvable viewpoints, falling back")
            return cls.empty()

        ordered = _greedy_order_with_dedup(
            unordered, start_xy=start_xy, dedup_radius_m=dedup_radius_m
        )
        log.info(
            "feature_tour: built %d viewpoints (from %d feature_ids) — %s",
            len(ordered),
            len(all_fids),
            ", ".join(f"{vp.fid}@({vp.xy[0]:.1f},{vp.xy[1]:.1f})" for vp in ordered),
        )
        return cls(viewpoints=ordered)


def _greedy_order_with_dedup(
    viewpoints: list[TourViewpoint],
    *,
    start_xy: tuple[float, float],
    dedup_radius_m: float,
) -> list[TourViewpoint]:
    """Greedy nearest-from-current ordering with proximity dedup.

    Ties (within 1e-3 m) on distance are broken by descending ``prob``
    (candidate targets first). A viewpoint within ``dedup_radius_m`` of
    any already-accepted viewpoint is dropped — one observation pass
    from altitude covers a 15 m cluster.
    """
    remaining = list(viewpoints)
    ordered: list[TourViewpoint] = []
    cur = (float(start_xy[0]), float(start_xy[1]))
    while remaining:
        remaining.sort(
            key=lambda vp: (
                round(math.hypot(vp.xy[0] - cur[0], vp.xy[1] - cur[1]), 3),
                -vp.prob,
            )
        )
        next_vp = remaining.pop(0)
        if any(
            math.hypot(next_vp.xy[0] - acc.xy[0], next_vp.xy[1] - acc.xy[1])
            < dedup_radius_m
            for acc in ordered
        ):
            continue
        ordered.append(next_vp)
        cur = next_vp.xy
    return ordered


def from_env_workdir(
    *,
    runtime_graph: object,
    bounds: Any,
    cell_size_m: float,
    start_xy: tuple[float, float],
    dedup_radius_m: float,
) -> FeatureTour:
    """Convenience: build a tour from ``SEARCH_COMPILE_WORKDIR``."""
    workdir = os.environ.get("SEARCH_COMPILE_WORKDIR")
    return FeatureTour.from_workdir(
        workdir,
        runtime_graph=runtime_graph,
        bounds=bounds,
        cell_size_m=cell_size_m,
        start_xy=start_xy,
        dedup_radius_m=dedup_radius_m,
    )
