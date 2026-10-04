"""The SAHI detect client, end to end over a mocked ``/segment``.

The ortho crop is bigger than SAM 3.1's 1008 encoder input, so ``detect``
takes the SAHI path: tile the frame, segment each tile 1:1, IoU-NMS across the
seams, then decode / split / project / colour once over the merged frame. This
pins what comes out the far end of that path for v1's consumers — a
``DetectedObject`` carrying a ``MaskRegion`` in FRAME coordinates, a world
position from the ortho affine, the tile cells and voxels the belief fold
reads, and a perceived colour.

No SAM server is involved: ``_post_segment_avoid_stale_pool`` is replaced with
a stub that segments a known square, so a geometry or wiring regression fails
here rather than on a node.
"""

from __future__ import annotations

import numpy as np
import pytest

from worlds.perception.geolocate import TileFrame
from worlds.perception.observation import Observation, view_square_corners_xy
from worlds.perception.sam import detect_client as dc
from worlds.perception.ortho.detection_stamping import (
    project_and_stamp_ortho_detections,
)
from worlds.util.mask_codec import encode_mask_record

FRAME_PX = 2016
POSE_XY = (200.0, 600.0)
HALF_M = 115.0  # a 230 m view square, the 125 m start-band stop
# A 40x40 px square of car in FRAME pixels, placed where exactly ONE SAHI tile
# sees it: the 3x3 grid starts at {0, 504, 1008}, so rows/cols >= 1512 belong to
# the last tile alone. One tile, one detection — the seam-duplication case is
# the NMS's, not this test's.
CAR_BBOX = (1550, 1550, 1589, 1589)


def _observation() -> Observation:
    rgb = np.zeros((FRAME_PX, FRAME_PX, 3), dtype=np.uint8)
    rgb[..., :] = (60, 60, 60)  # asphalt
    r0, c0, r1, c1 = CAR_BBOX
    rgb[r0 : r1 + 1, c0 : c1 + 1] = (180, 40, 40)  # a red car
    return Observation(
        pose_xy=POSE_XY,
        altitude_m=125.0,
        yaw_deg=0.0,
        semantic=np.zeros((8, 8), dtype=np.int32),
        height=None,
        fov_m=2.0 * HALF_M,
        world_window=(POSE_XY[0] - HALF_M, POSE_XY[1] - HALF_M,
                      POSE_XY[0] + HALF_M, POSE_XY[1] + HALF_M),
        rgb=rgb,
        depth=np.full((FRAME_PX, FRAME_PX), 115.0, dtype=np.float32),
        ortho_view_corners_xy=tuple(
            (float(x), float(y))
            for x, y in view_square_corners_xy(POSE_XY, HALF_M, 0.0)
        ),
        tile=TileFrame(x_min=0.0, y_min=0.0, cell_size_m=2.0, grid_shape=(400, 400)),
    )


class _Concepts:
    def concepts_for(self, obs=None, instruction_hint=None):
        return ["car"]


def _stub_segment(*, picker, json_body):
    """Segment the car square, in the coordinates of whichever tile asked.

    ``_tile_bounds`` cannot be read from the request (the wire carries pixels,
    not bounds), so the stub decodes the tile it was handed and finds the car
    in it — which is exactly the cross-tile duplication SAHI's NMS exists to
    collapse.
    """
    import base64
    import io

    from PIL import Image

    tile = np.asarray(
        Image.open(io.BytesIO(base64.b64decode(json_body["image_b64"]))).convert("RGB")
    )
    red = (tile[..., 0] > 120) & (tile[..., 1] < 90)
    if not red.any():
        return {"detections": [], "image_shape_hw": list(tile.shape[:2])}
    record = encode_mask_record(red)
    return {
        "detections": [{**record, "object_id": 0, "label": "car", "score": 0.9}],
        "image_shape_hw": list(tile.shape[:2]),
    }


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(dc, "_post_segment_avoid_stale_pool", _stub_segment)
    dc.set_color_palette("citynav")
    return dc.SamDetectClient(
        concept_provider=_Concepts(),
        sahi=True,
        sahi_overlap=0.2,
        sahi_nms_iou=0.5,
        min_area_px=32,
        max_per_step=1024,
    )


def test_sahi_tiles_a_2016_frame_into_native_tiles() -> None:
    """Vacuity floor: the frame really is tiled, 3x3 at 1008 native."""
    bounds = dc.SamDetectClient._tile_bounds(FRAME_PX, FRAME_PX, 0.2)
    assert len(bounds) == 9
    for r0, r1, c0, c1 in bounds:
        assert (r1 - r0, c1 - c0) == (1008, 1008)


def test_detect_returns_one_car_in_frame_coordinates(client) -> None:
    dets = client.detect(_observation(), POSE_XY, instruction_hint="find the red car")
    assert len(dets) == 1, [d.metadata["pixel_bbox"] for d in dets]
    det = dets[0]

    # The mask is a region in FRAME coordinates, boxed on the car.
    assert det.mask is not None
    assert det.mask.frame_shape == (FRAME_PX, FRAME_PX)
    assert det.mask.bbox == CAR_BBOX
    assert det.pixel_bbox == CAR_BBOX
    assert det.pixel_mask.shape == (FRAME_PX, FRAME_PX)

    # World position: the car sits a touch north-west of the pose, and the
    # ortho affine says by how much (0.1141 m per frame pixel at this span).
    m_per_px = (2.0 * HALF_M) / (FRAME_PX - 1)
    want_x = POSE_XY[0] - HALF_M + (0.5 * (CAR_BBOX[1] + CAR_BBOX[3])) * m_per_px
    want_y = POSE_XY[1] + HALF_M - (0.5 * (CAR_BBOX[0] + CAR_BBOX[2])) * m_per_px
    assert det.world_xy[0] == pytest.approx(want_x, abs=0.05)
    assert det.world_xy[1] == pytest.approx(want_y, abs=0.05)

    # What the belief fold reads off the detection.
    assert det.label == "car"
    assert det.class_hint == "pois"
    assert det.metadata["tile_cells"].shape[1] == 2
    assert det.metadata["voxel_set"].shape[1] == 3
    assert det.attributes["color"] == "red"


def test_paint_pass_projects_and_stamps(client) -> None:
    """The A4 seam: one pass gives tile cells, a world contour and a colour."""
    obs = _observation()
    dets = client.detect(obs, POSE_XY)
    tracked = project_and_stamp_ortho_detections(
        dets, view_corners_xy=obs.ortho_view_corners_xy, rgb=obs.rgb, tile=obs.tile
    )
    assert set(tracked) == {0}
    tp = tracked[0]
    assert tp.cell_count >= 1
    assert len(tp.cells) == tp.cell_count
    contour = dets[0].metadata["world_contour"]
    assert contour[0] == contour[-1] and len(contour) >= 4
