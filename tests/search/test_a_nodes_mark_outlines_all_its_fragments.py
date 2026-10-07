"""The Examiner's mark for a node outlines every fragment of it in the frame.

A frame can split one object into several masks that all land on one
runtime node, whose footprint is their union. The stop's mask for that node,
which the marked view outlines, is the union of those masks too, labelled
by the largest, whatever order the fragments arrive in.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from worlds.search.perception_fold import _masks_by_runtime_node
from worlds.util.mask_region import MaskRegion


def _fragment(track: str, label: str, r0: int, r1: int, c0: int, c1: int):
    full = np.zeros((40, 40), dtype=bool)
    full[r0:r1, c0:c1] = True
    return SimpleNamespace(metadata={"track_id": track}, label=label, mask=MaskRegion.from_full(full))


def test_two_fragments_on_one_node_mark_their_union_under_the_largest_label():
    inner = _fragment("wt_1", "car", 10, 14, 10, 14)  # 16 px
    whole = _fragment("wt_2", "red car", 12, 20, 12, 20)  # 64 px, 4 shared
    landed = {"wt_1": "detected_0", "wt_2": "detected_0"}
    for order in ([inner, whole], [whole, inner]):
        (entry,) = _masks_by_runtime_node(order, landed).values()
        assert entry["mask"].area == 76
        assert entry["label"] == "red car"
