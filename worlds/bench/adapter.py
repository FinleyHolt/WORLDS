"""CityNav → belief-compiler adapter.

Converts a CityNav episode (natural-language description, map id, ground-truth
target, landmark set) into a ``CompilerInput`` the reasoning engine can
consume, and projects the compiled grid back to world coordinates so the goal
prediction can be scored.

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
prior. The prior is the OSM bake (``worlds.bench.bake_osm_tiles``); the
scene I/O below reads and writes its ``_scene.npz`` sidecar, one
``LabelMask`` per category.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np

from worlds.sws.scene import LabelMask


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
    target_xy: tuple[float, float]  # mean of target_positions (xy)
    target_object_ids: list[int]
    marker_positions: list[tuple[float, float, float]]
    raw: dict  # underlying JSON row for provenance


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
        target_xy=(tx, ty),
        target_object_ids=list(row.get("object_ids") or []),
        marker_positions=markers,
        raw=row,
    )


# ---------------------------------------------------------------------------
# Scene I/O: _scene.npz sidecar
# ---------------------------------------------------------------------------


def save_scene(path: Path, scene: list[LabelMask], grid_shape: tuple[int, int]) -> None:
    """Persist a ``list[LabelMask]`` as a ``.npz`` file.

    Layout: ``labels`` (U-array), ``masks`` ((N, H, W) bool), ``sources``
    (U-array), ``priority_hints`` (float32), ``grid_shape`` (2,).
    """
    H, W = grid_shape
    if scene:
        labels = np.array([lm.label for lm in scene], dtype=object)
        masks = np.stack([lm.mask for lm in scene], axis=0).astype(bool)
        sources = np.array([lm.source for lm in scene], dtype=object)
        priorities = np.array([lm.priority_hint for lm in scene], dtype=np.float32)
    else:
        labels = np.array([], dtype=object)
        masks = np.zeros((0, H, W), dtype=bool)
        sources = np.array([], dtype=object)
        priorities = np.zeros((0,), dtype=np.float32)
    np.savez_compressed(
        path,
        labels=labels,
        masks=masks,
        sources=sources,
        priority_hints=priorities,
        grid_shape=np.array([H, W], dtype=np.int32),
    )


def load_scene(path: Path) -> tuple[list[LabelMask], tuple[int, int]]:
    """Load a ``_scene.npz`` sidecar back into a ``list[LabelMask]`` + grid shape."""
    data = np.load(path, allow_pickle=True)
    H, W = (int(v) for v in data["grid_shape"])
    labels = [str(x) for x in data["labels"]]
    masks = np.asarray(data["masks"], dtype=bool)
    sources = [str(x) for x in data["sources"]]
    priorities = [float(x) for x in data["priority_hints"]]
    scene = [
        LabelMask(
            label=labels[i],
            mask=masks[i],
            source=sources[i],
            metadata={},
            priority_hint=priorities[i],
        )
        for i in range(len(labels))
    ]
    return scene, (H, W)


