"""A camera frame's ground footprint is the view square's geometry, generalised.

The projector inverts an affine over four ground corners; the bench's ortho
crop hands it the view square, a live frame hands it the sensor's rectangle.
A 90 degree square sensor must reproduce the view square corner for corner,
the PX4 quadrotor's 4:3 frame must shorten the along-track half-side by its
aspect, and a mask drawn on the frame must land on the tile cells the
corners say it covers. Vacuity floor: the projection returns cells, and
more than a handful of them.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from worlds.perception.frame_observation import live_observation
from worlds.perception.geolocate import TileFrame, project_mask_to_world_ortho
from worlds.perception.observation import frame_corners_xy
from worlds.perception.sensor_spec import resolve_sensor
from worlds.util.mask_region import MaskRegion

SQUARE = resolve_sensor("nadir_1008_90")
ARCHER = resolve_sensor("archer_imx290_nadir")
GROUND = 16.740608
ALT = 86.0
H = ALT - GROUND


def _project(region, obs, tile):
    """``region`` on ``obs`` projected as the segmenter projects a mask: its
    world centroid and the tile cells it covers."""
    return project_mask_to_world_ortho(
        region, depth=obs.depth, altitude_m=obs.altitude_m,
        view_corners_xy=obs.ortho_view_corners_xy, tile=tile,
    )


@pytest.mark.parametrize("yaw", [0.0, 45.0, 210.0])
def test_square_sensor_is_the_view_square(yaw):
    pose = (1204.0, 395.0)
    half = H * math.tan(math.radians(SQUARE.intrinsics.hfov_deg) / 2)
    got = frame_corners_xy(pose, half_across_m=half, half_along_m=half, yaw_deg=yaw)
    for g, exp in zip(got, frame_corners_xy(pose, half_across_m=H, half_along_m=H, yaw_deg=yaw)):
        assert np.allclose(g, exp, atol=1e-9)


def test_a_square_frame_facing_north_is_the_view_square():
    pose = (1204.0, 395.0)
    frame = np.zeros((1008, 1008, 3), dtype=np.uint8)
    obs = live_observation(
        frame, pose_xy=pose, altitude_m=ALT, yaw_deg=0.0, sensor=SQUARE,
        ground_z_m=GROUND, tile=TileFrame(0.0, 0.0, 2.0, (584, 781)),
    )
    want = frame_corners_xy(pose, half_across_m=H, half_along_m=H, yaw_deg=0.0)
    assert len(obs.ortho_view_corners_xy) == 4
    for got, exp in zip(obs.ortho_view_corners_xy, want):
        assert np.allclose(got, exp, atol=1e-9)
    assert obs.depth.shape == (1008, 1008) and float(obs.depth.min()) == pytest.approx(H)


def test_archer_frame_is_shorter_along_track():
    pose = (100.0, 200.0)
    corners = frame_corners_xy(
        pose,
        half_across_m=H * math.tan(math.radians(ARCHER.intrinsics.hfov_deg) / 2),
        half_along_m=H * math.tan(math.radians(ARCHER.intrinsics.vfov_deg) / 2),
        yaw_deg=0.0,
    )
    fl, fr, br, bl = corners
    # Facing north: left is west, front is north; 73.74 deg VFOV is 3/4 of the
    # 90 deg HFOV half-side, the 4:3 frame.
    assert fl == pytest.approx((100.0 - H, 200.0 + 0.75 * H), abs=1e-3)
    assert fr == pytest.approx((100.0 + H, 200.0 + 0.75 * H), abs=1e-3)
    assert br == pytest.approx((100.0 + H, 200.0 - 0.75 * H), abs=1e-3)
    assert bl == pytest.approx((100.0 - H, 200.0 - 0.75 * H), abs=1e-3)
    east = frame_corners_xy(pose, half_across_m=H, half_along_m=0.75 * H, yaw_deg=90.0)
    assert east[0] == pytest.approx((100.0 + 0.75 * H, 200.0 + H), abs=1e-3)


def test_a_mask_on_the_frame_lands_on_the_cells_under_it():
    pose = (400.0, 300.0)
    tile = TileFrame(0.0, 0.0, 2.0, (584, 781))
    frame = np.zeros((768, 1024, 3), dtype=np.uint8)
    obs = live_observation(
        frame, pose_xy=pose, altitude_m=ALT, yaw_deg=0.0, sensor=ARCHER,
        ground_z_m=GROUND, tile=tile,
    )
    # A block in the frame's top-left quadrant: north-west of the pose.
    mask = np.zeros((768, 1024), dtype=bool)
    mask[100:200, 100:300] = True
    region = MaskRegion.from_full(mask)
    proj = _project(region, obs, tile)
    assert proj is not None and len(proj.tile_cells) > 20
    cx, cy = proj.world_xy
    assert cx < pose[0] and cy > pose[1], (cx, cy)
    # Its extent in cells is the pixel block through the footprint, to a
    # cell on each side (a 27 x 13.5 m block touches 14 x 8 cells of 2 m).
    cells = np.asarray(proj.tile_cells)
    cols = cells[:, 1].max() - cells[:, 1].min() + 1
    rows = cells[:, 0].max() - cells[:, 0].min() + 1
    across_m = 200 / 1024 * 2 * H
    along_m = 100 / 768 * 2 * 0.75 * H
    assert abs(cols * tile.cell_size_m - across_m) <= 2 * tile.cell_size_m
    assert abs(rows * tile.cell_size_m - along_m) <= 2 * tile.cell_size_m
    assert len(proj.tile_cells) == rows * cols


def test_below_the_floor_refuses():
    with pytest.raises(ValueError):
        live_observation(
            np.zeros((8, 8, 3), np.uint8), pose_xy=(0.0, 0.0), altitude_m=GROUND,
            yaw_deg=0.0, sensor=SQUARE, ground_z_m=GROUND,
            tile=TileFrame(0.0, 0.0, 2.0, (10, 10)),
        )


@pytest.mark.parametrize("yaw", [90.0, 37.0, 250.0])
def test_north_up_turns_the_frame_and_keeps_every_pixel_on_its_ground(yaw):
    """A mask drawn on the frame lands on the same tile cells whether the frame
    is handed over with its corners at the vehicle's heading (rectified onto
    them) or sized from the sensor and turned north-up."""
    pose = (400.0, 300.0)
    tile = TileFrame(0.0, 0.0, 2.0, (584, 781))
    frame = np.zeros((768, 1024, 3), dtype=np.uint8)
    frame[100:200, 100:300] = 200  # a bright block, front-left of the vehicle
    at_heading = frame_corners_xy(
        pose,
        half_across_m=H * math.tan(math.radians(ARCHER.intrinsics.hfov_deg) / 2),
        half_along_m=H * math.tan(math.radians(ARCHER.intrinsics.vfov_deg) / 2),
        yaw_deg=yaw,
    )
    heading = live_observation(frame, pose_xy=pose, altitude_m=ALT, yaw_deg=yaw, sensor=ARCHER,
                               ground_z_m=GROUND, tile=tile, corners_xy=at_heading)
    north = live_observation(frame, pose_xy=pose, altitude_m=ALT, yaw_deg=yaw, sensor=ARCHER,
                             ground_z_m=GROUND, tile=tile)
    hfl, hfr, _hbr, hbl = heading.ortho_view_corners_xy
    assert hfl[0] == hbl[0] and hfl[1] == hfr[1]
    fl, fr, br, bl = north.ortho_view_corners_xy
    assert fl[0] < fr[0] and fl[1] > bl[1] and fl[0] == bl[0] and fl[1] == fr[1]
    # The turned canvas's empty corners carry no depth (a quarter turn leaves none).
    assert float(north.depth.max()) == pytest.approx(H)
    assert (float(north.depth.min()) == 0.0) == (yaw % 90 != 0)
    assert north.depth[north.depth.shape[0] // 2, north.depth.shape[1] // 2] == pytest.approx(H)
    mask_h = MaskRegion.from_full(heading.rgb[..., 0] > 100)
    mask_n = MaskRegion.from_full(north.rgb[..., 0] > 100)
    cells_h = _project(mask_h, heading, tile)
    cells_n = _project(mask_n, north, tile)
    assert cells_h is not None and cells_n is not None and len(cells_h.tile_cells) > 20
    a = {tuple(c) for c in cells_h.tile_cells.tolist()}
    b = {tuple(c) for c in cells_n.tile_cells.tolist()}
    overlap = len(a & b) / len(a | b)
    assert overlap > 0.8, overlap
    assert abs(cells_h.world_xy[0] - cells_n.world_xy[0]) < 2.0
    assert abs(cells_h.world_xy[1] - cells_n.world_xy[1]) < 2.0


def test_given_corners_are_taken_as_the_frame_footprint():
    """A caller that posed the frame hands its corners over; a north-up
    rectangle's are the canvas's own, the pixels untouched, and a mask lands
    under them."""
    pose = (400.0, 300.0)
    tile = TileFrame(0.0, 0.0, 2.0, (584, 781))
    frame = np.zeros((600, 600, 3), dtype=np.uint8)
    corners = [(340.0, 360.0), (460.0, 360.0), (460.0, 240.0), (340.0, 240.0)]
    obs = live_observation(frame, pose_xy=pose, altitude_m=ALT, yaw_deg=111.0, sensor=ARCHER,
                           ground_z_m=GROUND, tile=tile, corners_xy=corners)
    assert obs.ortho_view_corners_xy == tuple(corners) and obs.rgb.shape == (600, 600, 3)
    frame[100:140, 200:260] = (10, 200, 30)
    same = live_observation(frame, pose_xy=pose, altitude_m=ALT, yaw_deg=111.0, sensor=ARCHER,
                            ground_z_m=GROUND, tile=tile, corners_xy=corners)
    assert np.array_equal(same.rgb, frame) and float(same.depth.min()) == pytest.approx(H)
    mask = np.zeros((600, 600), dtype=bool)
    mask[0:60, 0:60] = True  # the frame's top-left: the FL corner's ground
    proj = _project(MaskRegion.from_full(mask), obs, tile)
    assert proj is not None and len(proj.tile_cells) > 5
    assert abs(proj.world_xy[0] - 346.0) < 3.0 and abs(proj.world_xy[1] - 354.0) < 3.0


def test_a_small_frame_is_upscaled_to_the_ortho_regime():
    """A 1024-wide camera frame is read at the size the ortho crop is
    (``rgb_upscale_px``), by a whole factor, with its footprint unchanged;
    a frame already that large is left alone. Vacuity floor: the depth
    plane follows the pixels."""
    sensor = resolve_sensor("archer_imx290_nadir")
    tile = TileFrame(x_min=0.0, y_min=0.0, cell_size_m=2.0, grid_shape=(600, 800))
    small = np.zeros((768, 1024, 3), dtype=np.uint8)
    obs = live_observation(small, pose_xy=(400.0, 300.0), altitude_m=86.0, yaw_deg=0.0, sensor=sensor,
                           ground_z_m=16.0, tile=tile, upscale_px=2016)
    assert obs.rgb.shape[:2] == (1536, 2048) and obs.depth.shape == obs.rgb.shape[:2]
    plain = live_observation(small, pose_xy=(400.0, 300.0), altitude_m=86.0, yaw_deg=0.0, sensor=sensor,
                             ground_z_m=16.0, tile=tile)
    assert plain.rgb.shape[:2] == (768, 1024)
    assert np.allclose(np.asarray(obs.ortho_view_corners_xy), np.asarray(plain.ortho_view_corners_xy))
    big = np.zeros((1536, 2048, 3), dtype=np.uint8)
    same = live_observation(big, pose_xy=(400.0, 300.0), altitude_m=86.0, yaw_deg=0.0, sensor=sensor,
                            ground_z_m=16.0, tile=tile, upscale_px=2016)
    assert same.rgb.shape[:2] == (1536, 2048)
