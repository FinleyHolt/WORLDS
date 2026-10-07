"""A detection just west or south of the tile lands on a cell off the tile,
not on the tile's edge cell: its cell index rounds down."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from worlds.search.perception_fold import _detection_to_mapobject


@pytest.mark.parametrize("xy, cell", [((-0.8, 21.0), (10, -1)), ((21.0, -0.2), (-1, 10)), ((3.0, 5.0), (2, 1))])
def test_a_detection_lands_on_the_cell_its_position_names(xy, cell):
    det = SimpleNamespace(
        world_xy=xy, attributes={}, class_hint="car", label="car", source_tier="sam3_1_image", confidence=0.9
    )
    node = _detection_to_mapobject(det, (0.0, 0.0), 2.0)
    assert node.centroid == cell
    assert node.bbox == (*cell, *cell)
