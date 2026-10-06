"""Stamp each ortho detection's footprint, world contour and colour.

The single paint pass every ortho perception site runs after ``detect``:
per detection, the footprint the graph upsert folds (the tile cells its mask
pixels with valid depth cover, ``metadata["tile_cells"]``, as a grid mask),
the native-precision ``world_contour``, and the deterministic M6 colour
mixture. The benchmark sweep's Phase A and the flight harness's stop both
call this, one body.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from worlds.perception.detection import DetectedObject
from worlds.perception.geolocate import TileFrame, TileProjectedMask, world_contour_from_region
from worlds.perception.viz.color import color_from_mask_m6


def _footprint(det: DetectedObject, tile: TileFrame) -> TileProjectedMask | None:
    """The detection's ``tile_cells`` as a grid mask; ``None`` when it covers
    no cell of the tile."""
    cells = (det.metadata or {}).get("tile_cells")
    if cells is None or not len(cells):
        return None
    cells = np.asarray(cells, dtype=np.int64).reshape(-1, 2)
    grid = np.zeros(tile.grid_shape, dtype=bool)
    grid[cells[:, 0], cells[:, 1]] = True
    return TileProjectedMask(grid_mask=grid)


def project_and_stamp_ortho_detections(
    detections: Sequence[DetectedObject],
    *,
    view_corners_xy: tuple,
    rgb: np.ndarray | None,
    tile: TileFrame,
) -> dict[int, TileProjectedMask]:
    """Return ``{detection_index: TileProjectedMask}`` for the detections
    whose mask covers a tile cell.

    Mutates those detections in place: ``metadata["world_contour"]`` and the
    ``color*`` attributes are stamped per the gates below. ``rgb`` is the
    crop the masks were segmented on; ``None`` disables color stamping.
    """
    tracked: dict[int, TileProjectedMask] = {}
    for i, det in enumerate(detections):
        if det.mask is None:
            continue
        region = det.mask
        tp = _footprint(det, tile)
        # The world contour: the mask's outline at native pixel precision,
        # through the same view-square affine.
        if (
            tp is not None
            and isinstance(det.metadata, dict)
            and not det.metadata.get("world_contour")
        ):
            wc = world_contour_from_region(region, view_corners_xy)
            if wc:
                det.metadata["world_contour"] = wc
        # The colour: the M6 mixture string (``viz/color.py``). It replaces
        # the segmenter's nearest-palette word (the read that carries
        # ``color_rgb``) and keeps a colour any other source set.
        if (
            tp is not None
            and isinstance(det.attributes, dict)
            and rgb is not None
            and (
                "color" not in det.attributes
                or "color_rgb" in det.attributes
            )
        ):
            mix = color_from_mask_m6(np.asarray(rgb), region)
            if mix:
                det.attributes["color"] = mix["color"]
                det.attributes["color_conf"] = f"{mix['color_conf']:.3f}"
                det.attributes["color_shade"] = mix["color_shade"]
                det.attributes["color_flag"] = mix["color_flag"]
        if tp is not None:
            tracked[i] = tp
    return tracked
