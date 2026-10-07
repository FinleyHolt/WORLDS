"""A baked ortho fills its interior holes and leaves boundary no-data black.

``fill_ortho_holes`` splits ``alpha == 0`` no-data by 4-connectivity: a
component touching the frame edge stays black (alpha 0, its height left
for the caller to clear), and any other is filled, RGB by TELEA inpainting
over a mask that also covers the black fringe near the hole (so no colour
is drawn from black), height by the nearest covered pixel, alpha to 255.
Every covered pixel comes back as it went in.
"""

from __future__ import annotations

import numpy as np

from worlds.perception.ortho.ortho_fill import fill_ortho_holes

COLOUR = (100, 150, 200)


def _ortho():
    rgb = np.empty((20, 20, 3), np.uint8)
    rgb[:] = COLOUR
    height = np.full((20, 20), 5.0, np.float32)
    height[:, 10:] = 9.0
    alpha = np.full((20, 20), 255, np.uint8)
    for rows, cols in ((slice(8, 10), slice(8, 10)),    # an interior hole
                       (slice(0, 20), slice(0, 2)),     # no-data along the west edge
                       (slice(5, 7), slice(3, 5))):     # a hole one pixel from it
        rgb[rows, cols] = 0
        height[rows, cols] = 0.0
        alpha[rows, cols] = 0
    return rgb, height, alpha


def test_interior_holes_fill_and_the_edges_no_data_stays_black():
    rgb, height, alpha = _ortho()
    out_rgb, out_height, out_alpha = fill_ortho_holes(rgb, height, alpha)

    holes = np.zeros((20, 20), bool)
    holes[8:10, 8:10] = holes[5:7, 3:5] = True
    edge = np.zeros((20, 20), bool)
    edge[:, :2] = True
    assert (out_alpha[holes] == 255).all() and (out_alpha[edge] == 0).all()
    assert (out_rgb[edge] == 0).all() and (out_height[edge] == 0.0).all()
    # Filled from the covered pixels only: the colour around them, never black.
    assert np.abs(out_rgb[holes].astype(int) - COLOUR).max() <= 3
    # Height takes the nearest covered pixel's value, not a blend.
    assert set(np.unique(out_height[holes])) <= {5.0, 9.0}
    assert out_height[8, 9] == 5.0 and out_height[5, 3] == 5.0
    # Covered pixels pass through unchanged.
    covered = ~holes & ~edge
    assert (out_rgb[covered] == rgb[covered]).all() and (out_height[covered] == height[covered]).all()


def test_an_ortho_with_no_hole_comes_back_unchanged():
    rgb, height, alpha = _ortho()
    rgb[:], height[:], alpha[:] = COLOUR, 5.0, 255
    out = fill_ortho_holes(rgb, height, alpha)
    assert all((a == b).all() for a, b in zip(out, (rgb, height, alpha)))
