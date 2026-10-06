"""The block an episode flies over: its baked prior, loaded and checked.

Paper §III-B, "Representation and initialization": the Structured World
State is initialized from OpenStreetMap geometry and tags, so the Reasoners
can ground anchors and enumerate candidates before any observation. On
CityNav that prior is the bake of ``tiles/citynav_2m_osmv3`` (§IV-A,
"Inputs and movement contract": OSM-only, rasterized at 2 m; no CityRefer
object catalog, per-object description or answer-key coordinate enters the
graph or the tools). This module loads a baked block's meta, scene and
feature catalogue (:func:`load_block_assets`), holds the catalogue to that
wall at load (:func:`_assert_descriptions_wall`), and names every piece of a
block an episode would fail to load (:func:`block_asset_problems`), which
the CLI checks before the first episode flies. The graph itself is loaded
with the episode (:mod:`benchmarks.citynav.run.episode_setup`).
"""

from __future__ import annotations

import json
import logging
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from benchmarks.citynav.paths import rgbd_dir, tile_stem
from worlds.sws import LabelMask
from worlds.sws.graph import load_graph
from worlds.sws.scene import load_scene

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class WorldBounds:
    """Axis-aligned world extent for the tile, metres."""

    x_min: float
    y_min: float
    x_max: float
    y_max: float


@dataclass
class BlockAssets:
    """Prebaked state shared across episodes on the same block."""

    map_name: str
    bounds: WorldBounds
    cell_size_m: float
    scene: list[LabelMask]
    grid_shape: tuple[int, int]
    base_features: dict  # Prebaked features dict, loaded once per block.


def _assert_descriptions_wall(features: object, source_path: str) -> None:
    """CityRefer descriptions-wall regression guard. Walks the loaded
    features dict (the LLM-bound catalogue) and aborts loudly if any
    nested entry carries a ``description`` or ``descriptions`` field.

    The per-episode operator instruction is one item of the CityRefer
    object's NL description list. If the bake (or any upstream change)
    ever surfaces ``descriptions`` into the LLM-bound catalogue, the
    ranker can string-match the instruction back to the catalogue node
    that contains it and recover ground-truth position at rank 0 --
    silently flipping SR toward ~100% via label leak. The load-bearing
    wall is the bake (``benchmarks/citynav/bake_osm_tiles.py`` writes OSM rows,
    which carry no description); this is a defence-in-depth assertion that
    catches a regression at load time, before any LLM call. Ground-truth
    labels stay out of the agent loop.
    """

    def _walk(obj: object, path: str) -> None:
        if isinstance(obj, dict):
            for key, val in obj.items():
                if key in ("description", "descriptions"):
                    raise RuntimeError(
                        f"CityRefer descriptions-wall REGRESSION at "
                        f"{source_path}{path}: field {key!r} reached the "
                        f"LLM-bound features catalogue. This is a "
                        f"ground-truth label leak (the agent's per-episode "
                        f"instruction is one item of this list; the ranker "
                        f"would recover GT position by string-match). "
                        f"Re-bake with bake_osm_tiles.py; do NOT rely on "
                        f"the runtime denylist alone."
                    )
                _walk(val, f"{path}/{key}")
        elif isinstance(obj, list):
            for i, val in enumerate(obj):
                _walk(val, f"{path}[{i}]")

    _walk(features, "")


def load_block_assets(map_name: str, cell_size_m: float) -> BlockAssets:
    """A baked block's meta, scene and features (the agent-facing catalogue,
    walled against CityRefer descriptions), loaded once per episode.

    The bake's own ``cell_size_m`` wins over the config's. A missing sidecar
    raises ``FileNotFoundError`` naming the bake to run; the runner and a
    flight's harness both load a block through here.
    """
    stem = tile_stem(map_name)
    meta_path = Path(f"{stem}_meta.json")
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Missing {meta_path}. Run benchmarks.citynav.bake_osm_tiles for this block first."
        )
    meta = json.loads(meta_path.read_text())
    bounds = WorldBounds(
        x_min=meta["bounds"]["x_min"],
        y_min=meta["bounds"]["y_min"],
        x_max=meta["bounds"]["x_max"],
        y_max=meta["bounds"]["y_max"],
    )
    H, W = meta["grid_shape"]
    grid_shape = (int(H), int(W))

    # The tile's baked cell_size_m is authoritative; bounds + grid_shape
    # in the meta are computed against it, so any cfg-supplied value that
    # disagrees is a bug (would scale cell→world by the wrong factor and
    # send the planner off-tile). Prefer meta; fall back to the cfg arg
    # only when meta is missing the field (older bakes).
    meta_cell_size = meta.get("cell_size_m")
    if meta_cell_size is not None:
        meta_cell_size = float(meta_cell_size)
        if abs(meta_cell_size - cell_size_m) > 1e-6:
            log.warning(
                "  %s: meta cell_size_m=%.3f overrides cfg cell_size_m=%.3f",
                map_name,
                meta_cell_size,
                cell_size_m,
            )
        cell_size_m = meta_cell_size

    scene_path = Path(f"{stem}_scene.npz")
    if not scene_path.exists():
        raise FileNotFoundError(
            f"Missing {scene_path}. Run benchmarks.citynav.bake_osm_tiles for this block first."
        )
    scene, loaded_shape = load_scene(scene_path)
    if loaded_shape != grid_shape:
        grid_shape = loaded_shape

    feat_path = Path(f"{stem}_features.json")
    if not feat_path.exists():
        raise FileNotFoundError(
            f"Missing {feat_path}. Run benchmarks.citynav.bake_osm_tiles for this block first."
        )
    base_features = json.loads(feat_path.read_text())
    _assert_descriptions_wall(base_features, str(feat_path))

    return BlockAssets(
        map_name=map_name,
        bounds=bounds,
        cell_size_m=cell_size_m,
        scene=scene,
        grid_shape=grid_shape,
        base_features=base_features,
    )


#: What a corrupt or missing block file raises as it loads: a file that is
#: not there or not readable, an archive cut short, a JSON sidecar cut short.
BLOCK_ASSET_FAULTS = (OSError, EOFError, zipfile.BadZipFile, json.JSONDecodeError)


def block_asset_problems(
    map_name: str, cell_size_m: float, *, reads_mask_cache: bool
) -> list[str]:
    """What an episode on ``map_name`` would fail to load, one line per
    piece; empty when the block is complete.

    The pieces are the ones an episode reads: the meta, scene and features
    (``load_block_assets``), the graph, the mask-cache sidecar the bake
    ships beside it when the config reads it (``reads_mask_cache``), and the
    two ortho rasters the observation is cropped from. Each is opened, not
    only found, so a truncated file is named too. A sidecar that opens but
    no longer matches the graph is no problem: the episode rebuilds it.
    """
    from PIL import Image

    # Lifts PIL's pixel ceiling for the baked orthos, as every reader does.
    import worlds.perception.ortho.camera_model  # noqa: F401
    import rasterio

    problems: list[str] = []
    stem = tile_stem(map_name)
    try:
        load_block_assets(map_name, cell_size_m)
    except Exception as exc:  # a probe: every failure is reported, none swallowed
        problems.append(f"{map_name}: meta/scene/features: {exc}")
    try:
        load_graph(stem)
    except Exception as exc:  # a probe
        problems.append(f"{map_name}: graph: {exc}")
    if reads_mask_cache:
        try:
            with np.load(f"{stem}_mask_cache.npz", allow_pickle=True) as sidecar:
                sidecar.files
        except Exception as exc:  # a probe
            problems.append(f"{map_name}: mask cache: {exc}")
    rgbd = rgbd_dir()
    try:
        with Image.open(rgbd / f"{map_name}.png") as im:
            im.size
    except Exception as exc:  # a probe
        problems.append(f"{map_name}: raster {map_name}.png: {exc}")
    try:
        with rasterio.open(rgbd / f"{map_name}.tif") as src:
            src.bounds
    except Exception as exc:  # a probe
        problems.append(f"{map_name}: raster {map_name}.tif: {exc}")
    return problems
