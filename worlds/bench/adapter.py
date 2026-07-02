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

Every landmark in CityRefer maps directly to an open-vocabulary label string
(snake_case: ``building``, ``road``, ``water``, ``bridge``, ``wall``, ...).
The scene is a ``list[LabelMask]``: one mask per label with union semantics
across all landmarks of that type. The 13 SensatUrban / CityRefer classes
surface as 13 labels in the scene — no collapse into a fixed set.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np

from worlds.bench.eval import WorldBounds
from worlds.sws.graph.model import ObjectGraph, MapObject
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
# Open-vocab label conventions
# ---------------------------------------------------------------------------
#
# SensatUrban ships 13 classes; CityRefer ships 13 object_types. We emit one
# canonical open-vocab label per class/type. No collapsing. Priority hints
# only feed the int-grid shim at the dashboard boundary; the renderer is
# render-spec-only.

SENSAT_CLASSES: dict[int, str] = {
    0: "Ground",
    1: "High_Vegetation",
    2: "Buildings",
    3: "Walls",
    4: "Bridge",
    5: "Parking",
    6: "Rail",
    7: "Traffic_Road",
    8: "Street_Furniture",
    9: "Car",
    10: "Footpath",
    11: "Bike",
    12: "Water",
}

SENSAT_TO_LABEL: dict[int, str] = {
    0: "ground",
    1: "vegetation",
    2: "building",
    3: "wall",
    4: "bridge",
    5: "parking",
    6: "rail",
    7: "road",
    8: "street_furniture",
    9: "car",
    10: "footpath",
    11: "bike",
    12: "water",
}

OBJTYPE_TO_LABEL: dict[str, str] = {
    "Building": "building",
    "Wall": "wall",
    "Bridge": "bridge",
    "TrafficRoad": "road",
    "Rail": "rail",
    "Footpath": "footpath",
    "Parking": "parking",
    "Water": "water",
    "HighVegetation": "vegetation",
    "Ground": "ground",
    "StreetFurniture": "street_furniture",
    "Car": "car",
    "Bike": "bike",
}

LABEL_PRIORITY_HINT: dict[str, float] = {
    "water": 3.0,
    "building": 2.8,
    "bridge": 2.6,
    "wall": 2.5,
    "road": 2.0,
    "footpath": 1.8,
    "rail": 1.8,
    "parking": 1.5,
    "street_furniture": 1.2,
    "car": 1.1,
    "bike": 1.1,
    "vegetation": 0.8,
    "ground": 0.5,
}


def object_label(obj: CityRefObject) -> str | None:
    """Map a CityRefer object to its canonical scene label (or None)."""
    return OBJTYPE_TO_LABEL.get(obj.object_type)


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
    or a flat list — we handle both defensively.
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
    trajectory), so the legacy ``map::ann`` form collides for ~99% of
    the corpus. The row-index suffix disambiguates those rows so every
    scenario is uniquely addressable. Callers that don't care about
    per-row identity can still omit it and get the legacy id.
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
# World extent
# ---------------------------------------------------------------------------


def block_bounds(objects: list[CityRefObject], pad_m: float = 50.0) -> WorldBounds:
    """Axis-aligned extent covering all landmarks, padded by ``pad_m`` metres.

    Used when the rasterized tile isn't available; if it is, prefer the
    tile's own extent (see ``load_semantic_scene``).
    """
    if not objects:
        return WorldBounds(0.0, 0.0, 500.0, 500.0)
    xs = [o.position[0] for o in objects]
    ys = [o.position[1] for o in objects]
    return WorldBounds(
        x_min=min(xs) - pad_m,
        y_min=min(ys) - pad_m,
        x_max=max(xs) + pad_m,
        y_max=max(ys) + pad_m,
    )


def block_bounds_with_episodes(
    objects: list[CityRefObject],
    episode_points: Iterable[tuple[float, float]],
    pad_m: float = 50.0,
) -> WorldBounds:
    """Axis-aligned extent covering landmarks *and* episode points, padded.

    Episode targets come from CityNav trajectory annotations and can land
    outside the landmark footprint; unioning them into the tile extent is
    what keeps the belief grid from silently clipping the target at
    scoring time (``eval.world_to_grid``).
    """
    xs: list[float] = [o.position[0] for o in objects]
    ys: list[float] = [o.position[1] for o in objects]
    for x, y in episode_points:
        xs.append(float(x))
        ys.append(float(y))
    if not xs:
        return WorldBounds(0.0, 0.0, 500.0, 500.0)
    return WorldBounds(
        x_min=min(xs) - pad_m,
        y_min=min(ys) - pad_m,
        x_max=max(xs) + pad_m,
        y_max=max(ys) + pad_m,
    )


# ---------------------------------------------------------------------------
# Scene painting
# ---------------------------------------------------------------------------


def paint_scene_from_objects(
    objects: list[CityRefObject],
    bounds: WorldBounds,
    grid_shape: tuple[int, int],
    cell_size_m: float,
) -> list[LabelMask]:
    """Rasterize CityRefer landmark contours into a ``list[LabelMask]``.

    One mask per label present in the object set (``building``, ``road``,
    ``water``, ``bridge``, ``wall``, ``vegetation``, ``ground``, ...). Masks
    are unions over every landmark of that label. Unlabelled cells — cells
    no landmark covers — are simply not represented in the scene.
    """
    H, W = grid_shape
    by_label: dict[str, np.ndarray] = {}
    for obj in objects:
        label = object_label(obj)
        if label is None:
            continue
        mask = by_label.get(label)
        if mask is None:
            mask = np.zeros((H, W), dtype=bool)
            by_label[label] = mask
        cells = _rasterize_object(obj, bounds, grid_shape, cell_size_m)
        for r, c in cells:
            if 0 <= r < H and 0 <= c < W:
                mask[r, c] = True

    scene: list[LabelMask] = []
    for label, mask in by_label.items():
        if not mask.any():
            continue
        scene.append(
            LabelMask(
                label=label,
                mask=mask,
                source="citynav_cityrefer",
                metadata={},
                priority_hint=LABEL_PRIORITY_HINT.get(label, 1.0),
            )
        )
    return scene


# ---------------------------------------------------------------------------
# Features dict + ObjectGraph from CityRefer landmarks
# ---------------------------------------------------------------------------


def _rasterize_object(
    obj: CityRefObject,
    bounds: WorldBounds,
    grid_shape: tuple[int, int],
    cell_size_m: float,
) -> list[list[int]]:
    """Rasterize an object's footprint into ``[[row, col], ...]`` cells.

    Uses the 2D contour when available (rasterised via matplotlib Path), else
    falls back to the axis-aligned bbox from position+dimension.
    """
    H, W = grid_shape
    cells: list[list[int]] = []

    if obj.contour and len(obj.contour) >= 3:
        try:
            from matplotlib.path import Path as MplPath
        except ImportError:
            # Declared dependency; this fallback only fires in a
            # stripped-down env. The bbox path is coarser (contours
            # degrade to axis-aligned boxes).
            MplPath = None  # type: ignore[assignment]

        if MplPath is not None:
            poly = MplPath(np.asarray(obj.contour, dtype=float))
            xs = [p[0] for p in obj.contour]
            ys = [p[1] for p in obj.contour]
            col_min = max(0, int((min(xs) - bounds.x_min) / cell_size_m))
            col_max = min(W - 1, int((max(xs) - bounds.x_min) / cell_size_m))
            row_min = max(0, int((min(ys) - bounds.y_min) / cell_size_m))
            row_max = min(H - 1, int((max(ys) - bounds.y_min) / cell_size_m))
            if col_max >= col_min and row_max >= row_min:
                cc, rr = np.meshgrid(
                    np.arange(col_min, col_max + 1),
                    np.arange(row_min, row_max + 1),
                )
                centres_x = bounds.x_min + (cc + 0.5) * cell_size_m
                centres_y = bounds.y_min + (rr + 0.5) * cell_size_m
                pts = np.stack([centres_x.ravel(), centres_y.ravel()], axis=1)
                inside = poly.contains_points(pts).reshape(rr.shape)
                for r, c in zip(rr[inside], cc[inside]):
                    cells.append([int(r), int(c)])
                if cells:
                    return cells

    # Bbox fallback.
    cx, cy, _ = obj.position
    dx, dy, _ = obj.dimension
    x0, x1 = cx - dx / 2.0, cx + dx / 2.0
    y0, y1 = cy - dy / 2.0, cy + dy / 2.0
    col_min = max(0, int((x0 - bounds.x_min) / cell_size_m))
    col_max = min(W - 1, int((x1 - bounds.x_min) / cell_size_m))
    row_min = max(0, int((y0 - bounds.y_min) / cell_size_m))
    row_max = min(H - 1, int((y1 - bounds.y_min) / cell_size_m))
    # Always occupy at least the centre cell so tiny objects don't vanish.
    if col_max < col_min or row_max < row_min:
        col = max(0, min(W - 1, int((cx - bounds.x_min) / cell_size_m)))
        row = max(0, min(H - 1, int((cy - bounds.y_min) / cell_size_m)))
        return [[row, col]]
    for r in range(row_min, row_max + 1):
        for c in range(col_min, col_max + 1):
            cells.append([r, c])
    return cells


def build_features(
    objects: list[CityRefObject],
    bounds: WorldBounds,
    grid_shape: tuple[int, int],
    cell_size_m: float,
) -> tuple[dict, ObjectGraph]:
    """Produce ``(features_dict, ObjectGraph)`` keyed on open-vocab labels.

    Feature dict shape: ``{label: [feature_dict, ...]}``. Each feature carries
    ``name``, ``cells``, ``centroid_row``/``centroid_col``, ``cityref_id``,
    ``object_type``. The ObjectGraph is built in memory with no edges; the
    baked ``_graph.json`` written by ``bake_graphs.py`` carries the full
    edge set.
    """
    features: dict[str, list[dict]] = {}
    nodes: dict[str, MapObject] = {}

    per_label: dict[str, list[CityRefObject]] = {}
    for obj in objects:
        label = object_label(obj)
        if label is None:
            continue
        per_label.setdefault(label, []).append(obj)

    for label in sorted(per_label.keys()):
        objs = sorted(per_label[label], key=lambda o: int(o.id))
        feat_list: list[dict] = []
        for obj in objs:
            cells = _rasterize_object(obj, bounds, grid_shape, cell_size_m)
            if not cells:
                continue
            arr = np.array(cells)
            centroid_row = int(round(arr[:, 0].mean()))
            centroid_col = int(round(arr[:, 1].mean()))
            fid = f"cityref_{obj.id}"
            name = obj.name or obj.object_type or fid
            altitude_m = float(obj.position[2])
            height_m = float(obj.dimension[2])
            # ``descriptions`` deliberately stripped at the bake — see
            # worlds/bench/bake_citynav_features.py for the
            # CityNav-protocol leakage rationale (the agent gets one
            # description per episode as the operator instruction; the
            # full list is a label leak).
            feat: dict = {
                "name": name,
                "cells": cells,
                "centroid_row": centroid_row,
                "centroid_col": centroid_col,
                "cityref_id": obj.id,
                "object_type": obj.object_type,
                "altitude_m": altitude_m,
                "height_m": height_m,
            }
            feat_list.append(feat)
            tags: dict[str, str] = {"cityref_id": str(obj.id)}
            if obj.object_type:
                tags["object_type"] = obj.object_type
            tags["altitude_m"] = f"{altitude_m:.3f}"
            tags["height_m"] = f"{height_m:.3f}"
            nodes[fid] = MapObject(
                id=fid,
                class_name=label,
                name=name,
                tags=tags,
                centroid=(centroid_row, centroid_col),
                bbox=(
                    int(arr[:, 0].min()),
                    int(arr[:, 1].min()),
                    int(arr[:, 0].max()),
                    int(arr[:, 1].max()),
                ),
                cell_count=len(cells),
                orientation=None,
                orientation_confidence=0.0,
            )
        features[label] = feat_list

    graph = ObjectGraph(
        nodes=nodes,
        edges={fid: [] for fid in nodes},
        cell_size_m=float(cell_size_m),
    )
    return features, graph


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


# ---------------------------------------------------------------------------
# CompilerInput builder
# ---------------------------------------------------------------------------


@dataclass
class EpisodeContext:
    """Bundle returned alongside CompilerInput so the caller can score + plot."""

    episode: CityNavEpisode
    bounds: WorldBounds
    cell_size_m: float
    grid_shape: tuple[int, int]


