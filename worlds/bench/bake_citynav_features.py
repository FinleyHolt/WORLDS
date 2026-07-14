#!/usr/bin/env python3
"""Rebuild ``<block>_features.json`` from CityRefer ``objects.json``.

Each block's ``_features.json`` is the canonical input to
``worlds.sws.ingest.bake_graphs`` (``python -m
worlds.sws.ingest.bake_graphs``), which turns it into the
``_graph.npz`` / ``_nodes.json`` pair the runtime ObjectGraph reads.
The feature dicts written here carry the dataset's stable
``cityref_id``, ``altitude_m``, and ``height_m`` so
the baked graph nodes get ids of the form ``cityref_<id>`` (see
``worlds.sws.graph.builder.build_object_graph``) instead of the
class-indexed ``<class>_<i>``. The dataset's per-object handle survives
into the runtime graph.

Reuses the existing ``<block>_meta.json`` for bounds / grid_shape /
cell_size_m so the bake stays bit-identical with the prior raster
geometry. When a meta sidecar is missing, falls back to
``block_bounds`` over the CityRefer landmarks. Also rewrites the
``<block>_scene.npz`` raster from the CityRefer contours so the
semantic labels match the features they were rasterised from.

Usage::

    python -m worlds.bench.bake_citynav_features              # all blocks
    python -m worlds.bench.bake_citynav_features --map birmingham_block_0
    python -m worlds.bench.bake_citynav_features --tiles-dir tiles/citynav_2m
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from worlds.bench.adapter import (
    block_bounds,
    build_features,
    load_objects,
    paint_scene_from_objects,
    save_scene,
)
from worlds.bench.eval import WorldBounds
from worlds.bench.paths import OBJECTS_JSON, TILES_DIR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-5s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("bake_citynav_features")


# Sensaturban ships these three blocks with truncated raw point clouds
# (auto-memory: project_sensaturban_corrupt_blocks). CityRefer's
# ``objects.json`` still lists their landmarks, so the feature/graph
# bake is fine; the skip list is informational only.
_KNOWN_CORRUPT_BLOCKS: frozenset[str] = frozenset(
    {"cambridge_block_0", "cambridge_block_1", "cambridge_block_34"}
)


def _bounds_from_meta(meta: dict) -> tuple[WorldBounds, tuple[int, int], float]:
    b = meta["bounds"]
    bounds = WorldBounds(
        x_min=float(b["x_min"]),
        y_min=float(b["y_min"]),
        x_max=float(b["x_max"]),
        y_max=float(b["y_max"]),
    )
    grid_shape = (int(meta["grid_shape"][0]), int(meta["grid_shape"][1]))
    cell_size_m = float(meta.get("cell_size_m", 2.0))
    return bounds, grid_shape, cell_size_m


def _bounds_from_objects(
    objects, cell_size_m: float
) -> tuple[WorldBounds, tuple[int, int]]:
    lb = block_bounds(objects)
    H = max(1, int(round(lb.height_m / cell_size_m)))
    W = max(1, int(round(lb.width_m / cell_size_m)))
    bounds = WorldBounds(
        x_min=lb.x_min,
        y_min=lb.y_min,
        x_max=lb.x_min + W * cell_size_m,
        y_max=lb.y_min + H * cell_size_m,
    )
    return bounds, (H, W)


def bake_city(
    city: str, tiles_dir: Path, objs_by_map: dict[str, list]
) -> tuple[int, int]:
    """Rebuild the city-level aggregate ``<city>_features.json`` + ``<city>_scene.npz``.

    Bounds and grid_shape are read from the existing ``<city>_meta.json``
    (which the runtime treats as the canonical full-mode canvas); the
    bake is purely additive content into that frame. Object ids are
    namespaced as ``<block>_<obj_id>`` so the city aggregate has no
    collisions across blocks (every block restarts its CityRefer
    catalogue at 0). Returns (objects_emitted, blocks_unioned).
    """
    stem = tiles_dir / city
    meta_path = Path(f"{stem}_meta.json")
    if not meta_path.is_file():
        raise FileNotFoundError(
            f"missing {meta_path}; the feature bake can't infer the city canvas"
        )
    meta = json.loads(meta_path.read_text())
    bounds, grid_shape, cell_size_m = _bounds_from_meta(meta)

    blocks = sorted(b for b in objs_by_map if b.startswith(f"{city}_block_"))
    # Union every block's objects, tagging each with its source block so
    # the rasteriser can carry it through to build_features.
    namespaced: list = []
    for block in blocks:
        for obj in sorted(objs_by_map[block], key=lambda o: int(o.id)):
            ns_id = f"{block}_{obj.id}"
            namespaced.append((block, ns_id, obj))

    # Rasterise into the city canvas, keyed by ``<block>_<obj_id>`` so the
    # union has no collisions across blocks (each block restarts CityRefer
    # numbering at 0). We can't call ``build_features`` directly because
    # it uses integer ``obj.id`` for fid construction; the city path needs
    # string ids. Inlined rasterisation reuses the same primitives.
    from worlds.bench.adapter import _rasterize_object, object_label

    per_label_feats: dict[str, list[dict]] = {}
    per_label_objs: dict[str, list] = {}
    skipped_outside = 0
    for block, ns_id, obj in namespaced:
        label = object_label(obj)
        if label is None:
            continue
        cells = _rasterize_object(obj, bounds, grid_shape, cell_size_m)
        # Drop nodes whose rasterised footprint falls fully outside the
        # canonical canvas. ``_rasterize_object`` returns clipped cells,
        # so any object that survives has at least one cell in-bounds.
        if not cells:
            skipped_outside += 1
            continue
        import numpy as np

        arr = np.array(cells)
        # ``descriptions`` is intentionally NOT included in the bake.
        # The CityNav benchmark protocol provides the agent with ONE
        # description per episode (the operator instruction). The full
        # ``descriptions`` list of an object is a label leak: the agent
        # could string-match its single instruction back to the catalog
        # entry whose descriptions contain it and recover GT position
        # directly. Per Lee et al. 2024/2025 the official baselines
        # (Seq2Seq, CMA, MGP) consume only the instruction string +
        # RGB/depth observations + an optional Geographic Semantic Map
        # built from OSM landmarks + live perception, never from
        # cityrefer/objects.json. Honour that contract.
        feat = {
            "name": obj.name or obj.object_type or ns_id,
            "cells": cells,
            "centroid_row": int(round(arr[:, 0].mean())),
            "centroid_col": int(round(arr[:, 1].mean())),
            "cityref_id": ns_id,
            "object_type": obj.object_type,
            "altitude_m": float(obj.position[2]),
            "height_m": float(obj.dimension[2]),
            "block": block,
        }
        per_label_feats.setdefault(label, []).append(feat)
        per_label_objs.setdefault(label, []).append(obj)

    Path(f"{stem}_features.json").write_text(
        json.dumps(per_label_feats, separators=(",", ":"))
    )

    # Scene painting still uses the (untagged) object list; the rasteriser
    # is identical to the per-block path so cells stay consistent.
    flat_objs = [tup[2] for tup in namespaced]
    scene = paint_scene_from_objects(flat_objs, bounds, grid_shape, cell_size_m)
    save_scene(Path(f"{stem}_scene.npz"), scene, grid_shape)

    meta["labels"] = sorted({lm.label for lm in scene})
    meta["n_objects"] = len(flat_objs)
    if "blocks" not in meta:
        meta["blocks"] = blocks
    meta_path.write_text(json.dumps(meta, indent=2))

    mask_cache_path = Path(f"{stem}_mask_cache.npz")
    if mask_cache_path.is_file():
        mask_cache_path.unlink()

    log.info(
        "  %s aggregate: %d objects across %d blocks (grid=%s, "
        "bounds=(%.1f,%.1f)→(%.1f,%.1f); %d outside canvas)",
        city,
        len(flat_objs),
        len(blocks),
        grid_shape,
        bounds.x_min,
        bounds.y_min,
        bounds.x_max,
        bounds.y_max,
        skipped_outside,
    )
    return len(flat_objs) - skipped_outside, len(blocks)


def bake_block(map_name: str, tiles_dir: Path, default_cell_size_m: float) -> int:
    """Rebuild features + scene + meta for one block. Returns object count."""
    objs_by_map = load_objects(OBJECTS_JSON)
    if map_name not in objs_by_map:
        raise KeyError(f"{map_name!r} not in {OBJECTS_JSON}")
    objects = objs_by_map[map_name]

    tiles_dir.mkdir(parents=True, exist_ok=True)
    stem = tiles_dir / map_name
    meta_path = Path(f"{stem}_meta.json")
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text())
        bounds, grid_shape, cell_size_m = _bounds_from_meta(meta)
    else:
        cell_size_m = default_cell_size_m
        bounds, grid_shape = _bounds_from_objects(objects, cell_size_m)
        meta = {
            "block": map_name,
            "grid_shape": list(grid_shape),
            "cell_size_m": cell_size_m,
            "bounds": {
                "x_min": bounds.x_min,
                "y_min": bounds.y_min,
                "x_max": bounds.x_max,
                "y_max": bounds.y_max,
            },
        }

    features, _ = build_features(objects, bounds, grid_shape, cell_size_m)
    feat_path = Path(f"{stem}_features.json")
    feat_path.write_text(json.dumps(features, separators=(",", ":")))

    scene = paint_scene_from_objects(objects, bounds, grid_shape, cell_size_m)
    save_scene(Path(f"{stem}_scene.npz"), scene, grid_shape)

    meta["labels"] = sorted({lm.label for lm in scene})
    meta["n_objects"] = len(objects)
    meta_path.write_text(json.dumps(meta, indent=2))

    # Stale mask cache keys by node id; the id scheme changes from
    # ``<class>_<i>`` to ``cityref_<id>``, so any existing cache is
    # invalid. Delete; runtime will rebuild on first use.
    mask_cache_path = Path(f"{stem}_mask_cache.npz")
    if mask_cache_path.is_file():
        mask_cache_path.unlink()

    log.info(
        "  %s: %d objects across %d labels (grid=%s, bounds=(%.1f,%.1f)→(%.1f,%.1f))",
        map_name,
        len(objects),
        len(meta["labels"]),
        grid_shape,
        bounds.x_min,
        bounds.y_min,
        bounds.x_max,
        bounds.y_max,
    )
    return len(objects)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tiles-dir",
        default=str(TILES_DIR),
        help="Directory holding ``<block>_*`` sidecars (default: %(default)s)",
    )
    parser.add_argument(
        "--map",
        action="append",
        default=None,
        help="Specific map_name(s) to bake; repeatable. Default: every map "
        "present in CityRefer objects.json.",
    )
    parser.add_argument(
        "--cell-size-m",
        type=float,
        default=2.0,
        help="Grid cell size when no existing meta.json is present.",
    )
    parser.add_argument(
        "--skip-corrupt",
        action="store_true",
        help="Skip the three sensaturban-corrupt blocks "
        "(cambridge_block_{0,1,34}). Their CityRefer landmarks bake fine "
        "but downstream raster ingests fail.",
    )
    parser.add_argument(
        "--skip-city-aggregate",
        action="store_true",
        help="Skip the per-city aggregate (`<city>_features.json` /"
        "`<city>_scene.npz`) rebake. By default both birmingham and"
        "cambridge city canvases are rewritten with block-namespaced"
        "cityref ids so the runtime's city tile_scope has no node-id"
        "collisions.",
    )
    args = parser.parse_args(argv)

    tiles_dir = Path(args.tiles_dir).resolve()
    objs_by_map = load_objects(OBJECTS_JSON)
    if args.map:
        targets = list(args.map)
        unknown = [m for m in targets if m not in objs_by_map]
        if unknown:
            log.error("Unknown map(s) in objects.json: %s", unknown)
            return 2
    else:
        targets = sorted(objs_by_map.keys())

    skipped: list[str] = []
    total_objects = 0
    for map_name in targets:
        if args.skip_corrupt and map_name in _KNOWN_CORRUPT_BLOCKS:
            log.info("  %s: skipped (known-corrupt sensaturban block)", map_name)
            skipped.append(map_name)
            continue
        total_objects += bake_block(map_name, tiles_dir, args.cell_size_m)

    # City aggregate rebuild (always run unless the user opts out or
    # restricted to specific maps). The runtime's ``tile_scope=city``
    # reads ``<city>_features.json`` / ``<city>_nodes.json`` instead of
    # the per-block files, so this step is required for city-scope runs
    # to see CityRefer nodes at the right coordinates.
    if not args.skip_city_aggregate and not args.map:
        cities = sorted({m.split("_block_")[0] for m in targets if "_block_" in m})
        for city in cities:
            city_meta = tiles_dir / f"{city}_meta.json"
            if not city_meta.is_file():
                log.warning("  %s aggregate: no %s; skipping", city, city_meta)
                continue
            bake_city(city, tiles_dir, objs_by_map)

    log.info(
        "done: %d block(s) baked, %d skipped, %d total CityRefer objects",
        len(targets) - len(skipped),
        len(skipped),
        total_objects,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
