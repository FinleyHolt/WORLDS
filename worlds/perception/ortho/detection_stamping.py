"""Stamp each ortho detection's colour and collect its footprint, after
``detect``; the CityNav sweep and the flight harness's stop both call it.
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
    mask covers a tile cell (``metadata["tile_cells"]``), stamping their
    ``color*`` attributes from ``rgb``, the crop the masks were segmented on.
    """
    tracked: dict[int, np.ndarray] = {}
    for i, det in enumerate(detections):
        cells = det.metadata.get("tile_cells")
        if cells is not None:
            mix = color_from_mask(np.asarray(rgb), det.mask)
            if mix:
                det.attributes["color"] = mix["color"]
                det.attributes["color_conf"] = f"{mix['color_conf']:.3f}"
            tracked[i] = cells
    return tracked
