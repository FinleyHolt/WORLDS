"""A detection's footprint is the mask pixels that saw ground.

The ortho crop marks pixels with no raster under them by ``depth = 0``. A
detection's world position, its voxels and its ``tile_cells`` come from the
mask pixels with valid depth only, and the footprint the paint pass hands
the graph upsert is those same cells: a mask that runs off
the raster leaves no footprint over the part that saw nothing.
"""

from __future__ import annotations

import numpy as np

from worlds.perception.detection import DetectedObject
from worlds.perception.geolocate import TileFrame, project_mask_to_world_ortho
from worlds.perception.ortho.detection_stamping import project_and_stamp_ortho_detections
from worlds.util.mask_region import MaskRegion

FRAME = 100
# A 100 m north-up view square over (50, 50): about 1 m per frame pixel.
CORNERS = ((0.0, 100.0), (100.0, 100.0), (100.0, 0.0), (0.0, 0.0))
TILE = TileFrame(x_min=0.0, y_min=0.0, cell_size_m=2.0, grid_shape=(50, 50))


def test_the_stamped_footprint_is_the_cells_the_valid_pixels_cover():
    mask = np.zeros((FRAME, FRAME), dtype=bool)
    mask[20:40, 20:80] = True
    depth = np.full((FRAME, FRAME), 10.0, np.float32)
    depth[:, 50:] = 0.0  # the east half of the frame has no raster under it
    region = MaskRegion.from_full(mask)
    pm = project_mask_to_world_ortho(region, depth=depth, altitude_m=12.0, view_corners_xy=CORNERS, tile=TILE)
    det = DetectedObject(world_xy=pm.world_xy, label="car", confidence=0.9,
                         metadata={"tile_cells": pm.tile_cells}, mask=region, class_hint="pois", source_tier="sam3_1_image")

    tracked = project_and_stamp_ortho_detections(
        [det], rgb=np.zeros((FRAME, FRAME, 3), np.uint8))

    footprint = {tuple(int(v) for v in rc) for rc in tracked[0]}
    assert footprint == {tuple(int(v) for v in rc) for rc in pm.tile_cells}
    assert max(c for _r, c in footprint) * TILE.cell_size_m < 52.0  # nothing east of the raster's edge


def test_a_point_on_a_cell_boundary_falls_in_the_cell_it_starts():
    """World to cell is floor, as the off-tile fold rounds: a point on a
    boundary belongs to the cell east (north) of it, odd boundary or even."""
    from worlds.perception.geolocate import _tile_cells

    xs = np.array([2.0, 4.0, 6.0, 3.0])
    cells = _tile_cells(xs, np.full(4, 1.0), TILE)
    assert sorted(int(c) for _r, c in cells) == [1, 2, 3]
    cells = _tile_cells(np.full(2, 1.0), np.array([2.0, 6.0]), TILE)
    assert sorted(int(r) for r, _c in cells) == [1, 3]
