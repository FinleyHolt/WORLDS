"""Project ortho detections to tile cells + stamp contour/color attributes.

The single paint pass every ortho perception site runs after ``detect``:
per detection, project the pixel mask through the view-square affine,
back-fill the native-precision ``world_contour``, and stamp the
deterministic M6 color mixture. The benchmark sweep's Phase A and the
flight harness's stop both call this — one body, no mirrored copies to keep
in lockstep.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from worlds.perception.detection import DetectedObject
from worlds.perception.geolocate import (
    TileFrame,
    TileProjectedMask,
    project_mask_to_tile_cells_ortho,
    world_contour_from_region,
)
from worlds.perception.viz.color import color_from_mask_m6


def project_and_stamp_ortho_detections(
    detections: Sequence[DetectedObject],
    *,
    view_corners_xy: tuple,
    rgb: np.ndarray | None,
    tile: TileFrame,
) -> dict[int, TileProjectedMask]:
    """Return ``{detection_index: TileProjectedMask}`` for projectable masks.

    Mutates the detections in place: ``metadata["world_contour"]`` and the
    ``color*`` attributes are stamped per the gates below. ``rgb`` is the
    crop the masks were segmented on; ``None`` disables color stamping.
    """
    tracked: dict[int, TileProjectedMask] = {}
    for i, det in enumerate(detections):
        if det.mask is None:
            continue
        region = det.mask
        tp = project_mask_to_tile_cells_ortho(
            region,
            view_corners_xy=view_corners_xy,
            tile=tile,
        )
        # WORLD_CONTOUR (SAM ortho path): native-precision footprint
        # polygon from the pixel mask via the same view-square affine.
        if (
            tp is not None
            and isinstance(det.metadata, dict)
            and not det.metadata.get("world_contour")
        ):
            wc = world_contour_from_region(region, view_corners_xy)
            if wc:
                det.metadata["world_contour"] = wc
        # COLOR MIXTURE (C3b): deterministic color on the real path is a
        # mixture string, never an argmax word. It SUPERSEDES the
        # adapter's deterministic single-word median (same fidelity class
        # -- ``color_rgb`` alongside ``color`` is that path's signature)
        # but never overwrites a color set by another source (a color
        # WITHOUT color_rgb).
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
                # transient best-view carrier (stripped to best_view_px
                # in _detection_to_mapobject)
                det.attributes["color_px"] = str(region.area)
        if tp is not None:
            tracked[i] = tp
    return tracked
