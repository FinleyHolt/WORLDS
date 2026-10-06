"""The CityNav dataset as the harness reads it: a split row as an episode,
and the answer key.

``parse_episode`` turns one split row into a :class:`CityNavEpisode` (the
instruction, the block, the start pose and heading, the target the scorer
reads);
``load_objects`` reads CityRefer's ``objects.json``, the scorer's answer key.

The CityNav data schema mirrors upstream ``gsamllavanav/dataset/...``:
  * per-split JSON (e.g. ``data/citynav/citynav_val_seen.json``) is a list of
    MTurk trajectory dicts with fields ``area``, ``block``, ``descriptions``,
    ``target_positions``, ``marker_positions``, ``object_ids``, ``ann_ids``,
    ``trajectory``.
  * ``data/cityrefer/objects.json`` is a map ``map_name → list[CityReferObject]``,
    each object having ``id``, ``name``, ``object_type``, ``position`` (xyz centre),
    ``dimension`` (xyz extent), ``contour`` (2D polygon).

``objects.json`` is the bench's answer key: ``load_objects`` feeds scoring
and the split adapter, and nothing here turns a CityRefer object into a
prior. The prior is the OSM bake (``benchmarks.citynav.bake_osm_tiles``).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np


# ---------------------------------------------------------------------------
# Data schema
# ---------------------------------------------------------------------------


@dataclass
class CityRefObject:
    """A single landmark / referred object from ``objects.json``."""

    map_name: str
    id: int
    name: str
    object_type: str
    position: tuple[float, float, float]  # (x, y, z) centre, metres
    dimension: tuple[float, float, float]  # (dx, dy, dz) extent, metres
    contour: list[tuple[float, float]] = field(default_factory=list)  # 2D polygon
    descriptions: list[str] = field(default_factory=list)  # NL descriptors


@dataclass
class CityNavEpisode:
    """One row of a CityNav split JSON, enriched with resolved target / start."""

    map_name: str  # e.g. "birmingham_block_5"
    episode_id: str  # stable string id for logging
    description: str  # the NL instruction
    start_xy: tuple[float, float]  # first trajectory pose xy
    #: Upstream's start altitude, the row's ``trajectory[0]`` z (absolute, as
    #: every altitude here is).
    start_z: float
    target_xy: tuple[float, float]  # mean of target_positions (xy)
    target_object_ids: list[int]
    marker_positions: list[tuple[float, float, float]]
    raw: dict  # underlying JSON row for provenance
    #: Upstream's start yaw, as this tree's heading (degrees clockwise from
    #: north); ``None`` when the row's start pose carries none
    #: (:func:`start_heading_deg`).
    start_heading_deg: float | None = None


# ---------------------------------------------------------------------------
# Split + objects loading
# ---------------------------------------------------------------------------


def load_split(split_file: Path) -> list[dict]:
    """Load a CityNav split JSON (list of MTurk trajectory rows)."""
    with open(split_file) as f:
        return json.load(f)


def load_objects(objects_json: Path) -> dict[str, list[CityRefObject]]:
    """Load ``cityrefer/objects.json`` into a dict keyed by SensatUrban ``map_name``.

    CityRefer stores objects as a nested dict ``{map_name: {object_id: {...}}}``
    or a flat list; we handle both defensively.
    """
    with open(objects_json) as f:
        raw = json.load(f)

    by_map: dict[str, list[CityRefObject]] = {}

    def _mk(map_name: str, obj: dict) -> CityRefObject | None:
        try:
            pos = obj["position"]
            dim = obj["dimension"]
            contour_raw = obj.get("contour", []) or []
            descriptions_raw = obj.get("descriptions") or []
            return CityRefObject(
                map_name=map_name,
                id=int(obj["id"]),
                name=str(obj.get("name") or obj.get("object_name") or ""),
                object_type=str(obj.get("object_type") or obj.get("type") or ""),
                position=(float(pos[0]), float(pos[1]), float(pos[2])),
                dimension=(float(dim[0]), float(dim[1]), float(dim[2])),
                contour=[(float(p[0]), float(p[1])) for p in contour_raw],
                descriptions=[str(d) for d in descriptions_raw if d],
            )
        except (KeyError, TypeError, ValueError):
            return None

    if isinstance(raw, dict):
        for map_name, entries in raw.items():
            objs: list[CityRefObject] = []
            iterator: Iterable[dict]
            if isinstance(entries, dict):
                iterator = entries.values()
            else:
                iterator = entries
            for obj in iterator:
                parsed = _mk(map_name, obj)
                if parsed is not None:
                    objs.append(parsed)
            by_map[map_name] = objs
    elif isinstance(raw, list):
        for obj in raw:
            map_name = str(obj.get("map_name") or obj.get("scene_id") or "")
            if not map_name:
                continue
            parsed = _mk(map_name, obj)
            if parsed is not None:
                by_map.setdefault(map_name, []).append(parsed)

    return by_map


def start_heading_deg(start_pose: list) -> float | None:
    """The heading a row's ``trajectory[0]`` starts the drone at, as upstream
    reads it (``gsamllavanav/dataset/mturk_trajectory.py::MTurkTrajectory``):
    ``[x, y, z, yaw, pitch]`` carries the yaw, ``[x, y, z, dx, dy, dz]`` a
    direction whose yaw is ``atan2(dy, dx)``; upstream's yaw is radians
    counter-clockwise from east. Returned in this tree's heading convention
    (``run/action_snap.py``): degrees clockwise from north, in ``[0, 360)``.
    ``[x, y, z]`` (the repo's local mission sets) carries no heading:
    ``None``. Any other length is no start pose upstream reads, and raises.
    """
    if len(start_pose) == 3:
        return None
    if len(start_pose) == 5:
        yaw = float(start_pose[3])
    elif len(start_pose) == 6:
        yaw = math.atan2(float(start_pose[4]), float(start_pose[3]))
    else:
        raise ValueError(
            f"trajectory[0] has {len(start_pose)} values; upstream reads [x, y, z, yaw, pitch] "
            "or [x, y, z, dx, dy, dz]"
        )
    return (90.0 - math.degrees(yaw)) % 360.0


def parse_episode(row: dict, row_index: int | None = None) -> CityNavEpisode:
    """Coerce one split-JSON row into a CityNavEpisode.

    When ``row_index`` is supplied, append ``#<row_index>`` to the
    episode_id. CityNav reuses the same ``ann_ids[0]`` across many rows
    of the same block (each row carries one description on a shared
    trajectory), so the bare ``map::ann`` form collides for ~99% of
    the corpus. The row-index suffix disambiguates those rows so every
    scenario is uniquely addressable. Callers that don't care about
    per-row identity omit it and get the bare ``map::ann`` id.
    """
    area = str(row["area"])
    block = str(row["block"])
    # CityNav map_name convention.
    map_name = f"{area}_block_{block}" if "block" not in area else area
    descriptions = row.get("descriptions") or []
    ann_ids = row.get("ann_ids") or [0]
    base_id = f"{map_name}::{ann_ids[0]}"
    episode_id = base_id if row_index is None else f"{base_id}#{row_index}"

    target_positions = row.get("target_positions") or []
    if not target_positions:
        raise ValueError(f"Episode {episode_id} has no target_positions")
    tx = float(np.mean([p[0] for p in target_positions]))
    ty = float(np.mean([p[1] for p in target_positions]))

    trajectory = row.get("trajectory") or []
    if not trajectory:
        raise ValueError(f"Episode {episode_id} has no trajectory")
    start_xy = (float(trajectory[0][0]), float(trajectory[0][1]))

    markers = [
        (float(p[0]), float(p[1]), float(p[2]))
        for p in (row.get("marker_positions") or [])
    ]

    return CityNavEpisode(
        map_name=map_name,
        episode_id=episode_id,
        description=descriptions[0] if descriptions else "",
        start_xy=start_xy,
        start_z=float(trajectory[0][2]),
        target_xy=(tx, ty),
        target_object_ids=list(row.get("object_ids") or []),
        marker_positions=markers,
        raw=row,
        start_heading_deg=start_heading_deg(trajectory[0]),
    )
