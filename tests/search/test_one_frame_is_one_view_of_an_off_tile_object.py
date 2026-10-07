"""One frame is one view of an object, on or off the tile.

A live frame can reach past the tile's edge, and a detection there still
enters the graph at the place its world position names. When the segmenter
splits such an object into several masks in one frame, the frame still
counts once toward the node's views, as it does for an
object on the tile.
"""

from __future__ import annotations

import numpy as np

from tests.wire import map_object, perceive_stop


def _box(r0: int, r1: int, c0: int, c1: int) -> np.ndarray:
    mask = np.zeros((100, 100), dtype=bool)
    mask[r0:r1 + 1, c0:c1 + 1] = True
    return mask


def test_two_fragments_of_an_off_tile_car_in_one_frame_are_one_view(engine):
    loop = engine([map_object("parking_0", (50, 50), cls="parking", half=8)])
    # The 200 m tile ends at x = 200; this frame spans x 150..250, so its
    # east quarter (columns 50.. of the frame) lies off the tile.
    kw = dict(center_xy=(200.0, 100.0), half_m=50.0, tile=engine.tile)
    perceive_stop(loop, 0, [("car", _box(44, 51, 84, 91), 0.9)], **kw)
    # The same car split into its west and east halves, each 2 m off.
    perceive_stop(loop, 1, [("car", _box(44, 51, 84, 87), 0.9), ("car", _box(44, 51, 88, 91), 0.9)], **kw)

    (node,) = [n for n in loop.runtime_graph.nodes.values() if n.provenance == "detected"]
    assert node.observation_count == 2
