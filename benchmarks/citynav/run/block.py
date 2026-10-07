"""The block an episode flies over: its baked prior, loaded and checked.

The prior is the OSM-only bake of ``tiles/citynav_2m_osmv3``, rasterized at
2 m (§III-B, "Representation and initialization"; §IV-A, "Inputs and
movement contract": no CityRefer object catalog, description or answer-key
coordinate enters the graph or the tools). The graph itself is loaded with
the episode (:mod:`benchmarks.citynav.run.episode_setup`).
"""

from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from benchmarks.citynav.paths import rgbd_dir, tile_stem
from worlds.sws.graph import load_graph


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
    grid_shape: tuple[int, int]
    base_features: dict  # Prebaked features dict, loaded once per block.


def _assert_descriptions_wall(features: object, source_path: str) -> None:
    """Raise if any nested entry of the LLM-bound features catalogue carries
    a ``description`` or ``descriptions`` field. The episode's instruction is
    one of the CityRefer object's descriptions, so one in the catalogue would
    leak the answer. The bake writes none; this catches a regression."""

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
                        f"Re-bake with bake_osm_tiles.py."
                    )
                _walk(val, f"{path}/{key}")
        elif isinstance(obj, list):
            for i, val in enumerate(obj):
                _walk(val, f"{path}[{i}]")

    _walk(features, "")


def load_block_assets(map_name: str) -> BlockAssets:
    """A baked block's meta and features catalogue, the latter walled
    against CityRefer descriptions. A missing sidecar raises
    ``FileNotFoundError`` naming the bake to run."""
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
    cell_size_m = float(meta["cell_size_m"])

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
        grid_shape=grid_shape,
        base_features=base_features,
    )


#: What a corrupt or missing block file raises as it loads: a file that is
#: not there or not readable, an archive cut short, a JSON sidecar cut short.
BLOCK_ASSET_FAULTS = (OSError, EOFError, zipfile.BadZipFile, json.JSONDecodeError)


def block_asset_problems(map_name: str) -> list[str]:
    """What an episode on ``map_name`` would fail to load (meta and
    features, graph, mask-cache sidecar, the two ortho rasters), one line
    per piece. Each is opened, so a truncated file is named too."""
    from PIL import Image

    # Lifts PIL's pixel ceiling for the baked orthos, as every reader does.
    import worlds.perception.ortho.camera_model  # noqa: F401
    import rasterio

    problems: list[str] = []
    stem = tile_stem(map_name)
    try:
        load_block_assets(map_name)
    except Exception as exc:  # a probe: every failure is reported, none swallowed
        problems.append(f"{map_name}: meta/features: {exc}")
    try:
        load_graph(stem)
    except Exception as exc:  # a probe
        problems.append(f"{map_name}: graph: {exc}")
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
