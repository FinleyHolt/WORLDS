"""Runtime tile loader for pre-baked OSM + 3DEP terrain tiles.

Loads ``.npz`` tiles from a cache directory at init time. At episode
reset, ``sample()`` returns a random ``(scene, height_map, features)``
triple. No geo dependencies needed — just numpy.

The legacy ``.npz`` format carries a ``terrain`` int grid that used to be
the primary representation. ``TilePool`` decodes it into a
``list[LabelMask]`` on load via ``label_code_grid_to_scene`` so every
runtime consumer sees the same scene primitive the ingest path now
produces in memory.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from worlds.sws.scene import LabelMask, label_code_grid_to_scene

# Mirrors the mapping used by ``world_state.ingest.pipeline.save_tile``.
_LEGACY_CODE_LABEL: dict[int, str] = {0: "open", 1: "road", 2: "building", 3: "water"}
_LEGACY_PRIORITY: dict[str, float] = {
    "open": 0.0,
    "road": 2.0,
    "building": 2.5,
    "water": 3.0,
}


class TilePool:
    """Pool of pre-baked terrain tiles for runtime sampling.

    Parameters
    ----------
    tile_dir : str | Path
        Directory containing .npz tile files.
    grid_dim : int
        Expected grid dimension. Tiles with mismatched dimensions are skipped.
    """

    def __init__(self, tile_dir: str | Path, grid_dim: int):
        self._tiles: list[dict] = []
        tile_dir = Path(tile_dir)
        if not tile_dir.is_dir():
            raise FileNotFoundError(f"Tile directory not found: {tile_dir}")

        for npz_path in sorted(tile_dir.glob("*.npz")):
            try:
                data = np.load(npz_path, allow_pickle=False)
                terrain_grid = data["terrain"].astype(np.int32)
                height_map = data["height_map"].astype(np.float32)

                if terrain_grid.shape != (grid_dim, grid_dim):
                    continue
                if height_map.shape != (grid_dim, grid_dim):
                    continue

                scene = label_code_grid_to_scene(
                    terrain_grid,
                    _LEGACY_CODE_LABEL,
                    source="world_state_baked",
                    default_priority=_LEGACY_PRIORITY,
                )

                features_path = npz_path.with_name(npz_path.stem + "_features.json")
                features = None
                if features_path.exists():
                    try:
                        with open(features_path) as f:
                            features = json.load(f)
                    except (json.JSONDecodeError, OSError):
                        pass

                self._tiles.append(
                    {
                        "scene": scene,
                        "height_map": height_map,
                        "features": features,
                        "name": str(npz_path.stem),
                    }
                )
            except Exception:
                continue

    def __len__(self) -> int:
        return len(self._tiles)

    def sample(
        self, rng: np.random.Generator
    ) -> tuple[list[LabelMask], np.ndarray, dict | None] | None:
        """Sample a random tile.

        Returns
        -------
        tuple[list[LabelMask], np.ndarray, dict | None] | None
            ``(scene, height_map, features)`` or ``None`` if pool is empty.
        """
        if not self._tiles:
            return None
        tile = self._tiles[rng.integers(0, len(self._tiles))]
        features = tile["features"]
        if features is not None:
            features = {**features, "_tile_name": tile["name"]}
        scene = [
            LabelMask(
                label=lm.label,
                mask=lm.mask.copy(),
                source=lm.source,
                metadata=dict(lm.metadata),
                priority_hint=lm.priority_hint,
            )
            for lm in tile["scene"]
        ]
        return scene, tile["height_map"].copy(), features
