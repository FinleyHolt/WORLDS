"""Stamp each ortho detection's footprint and colour.

The single paint pass every ortho perception site runs after ``detect``:
per detection, the footprint the graph upsert folds (the tile cells its mask
pixels with valid depth cover, ``metadata["tile_cells"]``)
and the deterministic colour mixture. The benchmark sweep's Phase A and the
flight harness's stop both call this, one body.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from worlds.perception.detection import DetectedObject
from worlds.perception.viz.color import color_from_mask


def project_and_stamp_ortho_detections(
    detections: Sequence[DetectedObject],
    *,
    rgb: np.ndarray,
) -> dict[int, np.ndarray]:
    """Return ``{detection_index: tile_cells}`` for the detections whose
    mask covers a tile cell.

    Mutates those detections in place: their ``color*`` attributes are
    stamped per the gate below. ``rgb`` is the crop the masks were
    segmented on.
    """
    tracked: dict[int, np.ndarray] = {}
    for i, det in enumerate(detections):
        cells = det.metadata.get("tile_cells")
        # The colour: the mixture string (``viz/color.py``). It replaces
        # the segmenter's nearest-palette word.
        if cells is not None:
            mix = color_from_mask(np.asarray(rgb), det.mask)
            if mix:
                det.attributes["color"] = mix["color"]
                det.attributes["color_conf"] = f"{mix['color_conf']:.3f}"
            tracked[i] = cells
    return tracked
