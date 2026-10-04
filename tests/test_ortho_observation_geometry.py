"""The ortho crop delivers upstream's view square, at native resolution.

Two things are pinned, and they are different claims:

* **Geometry.** The four view-square ground corners ``[FL, FR, BR, BL]`` for a
  (block, altitude, yaw) triple are upstream CityNav's own, to floating-point
  precision. The expected values in :data:`UPSTREAM_CORNERS` were captured from
  upstream's ``gsamllavanav.observation.cropclient`` + ``space.view_area_corners``
  (the ``third_party/citynav`` submodule) before that path was retired, with the
  upstream pose convention ``Pose4D(x, y, alt, radians(90 - yaw_deg))``. Because
  the corners are unchanged, so are ``geolocate``'s pixel->world affine, the tile
  cells it rasterises, and every scored quantity derived from them.
* **Resolution.** The pixels are NOT upstream's. The crop is resampled from the
  0.1 m/px ortho at its own native span (``10 * side_m``, capped at the ortho
  loader's ``max_px``) instead of upstream's 224 warp, then normalised to the
  model input. Over the 100-150 m start band on birmingham_block_1 that is
  1799 / 2048 / 2048 px native -> 2016 px model input, which is what makes a
  4-6 px car a 35-50 px car.

The resolution half needs the rasters; the geometry half does not, so a tree
without ``$CITYNAV_ROOT`` still fails loudly if the view square moves.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from worlds.perception.observation import (
    crop_ortho_observation,
    resample_to_model_input,
    view_square_corners_xy,
)
from worlds.perception.ortho.ground_level import GROUND_LEVEL

# (map_name, pose_xy, altitude_m, yaw_deg) -> upstream [FL, FR, BR, BL]
UPSTREAM_CORNERS: dict[tuple, list[tuple[float, float]]] = {
    ("birmingham_block_1", (207.6, 600.0), 100.0, 0.0): [
        (117.62721669169363, 689.9727833083064),
        (297.5727833083064, 689.9727833083064),
        (297.5727833083064, 510.02721669169364),
        (117.62721669169362, 510.02721669169364),
    ],
    ("birmingham_block_1", (207.6, 600.0), 125.0, 45.0): [
        (207.6, 762.5960694583898),
        (370.19606945838984, 600.0),
        (207.6, 437.4039305416101),
        (45.00393054161012, 600.0),
    ],
    ("cambridge_block_4", (256.7, 1701.1), 150.0, 210.0): [
        (297.8980659362853, 1547.3467247522105),
        (102.94672475221063, 1659.9019340637146),
        (215.50193406371466, 1854.8532752477893),
        (410.45327524778935, 1742.2980659362852),
    ],
}

# Delivered pixels over birmingham_block_1, per start-band altitude:
# native span at 0.1 m/px (capped by the crop's max_px), then model input.
DELIVERED_PX = {100.0: 1799, 125.0: 2048, 150.0: 2048}
MODEL_INPUT_PX = 2016

RGBD_DIR = Path(
    os.environ.get(
        "SEARCH_CITYNAV_RGBD_DIR",
        str(
            Path(os.environ.get("CITYNAV_ROOT", "~/datasets/citynav-arxiv"))
            / "data"
            / "rgbd_upstream"
        ),
    )
).expanduser()

_HAVE_RASTERS = (RGBD_DIR / "birmingham_block_1.png").is_file()
needs_rasters = pytest.mark.skipif(
    not _HAVE_RASTERS, reason=f"no CityNav rasters under {RGBD_DIR}"
)


def test_view_square_corners_match_upstream() -> None:
    """Every pinned triple reproduces upstream's corners exactly."""
    for (map_name, pose_xy, alt, yaw), want in UPSTREAM_CORNERS.items():
        half = float(alt) - float(GROUND_LEVEL[map_name])
        got = np.asarray(view_square_corners_xy(pose_xy, half, yaw), dtype=float)
        assert got.shape == (4, 2)
        np.testing.assert_allclose(got, np.asarray(want, dtype=float), atol=1e-9)


def test_pinned_triples_cover_the_start_band_and_off_axis_yaws() -> None:
    """Vacuity floor: the pins are not all one altitude at due north.

    A geometry gate that only ever checks yaw 0 cannot see a rotation bug,
    and one that checks a single altitude cannot see a ground-level bug.
    """
    yaws = {k[3] for k in UPSTREAM_CORNERS}
    alts = {k[2] for k in UPSTREAM_CORNERS}
    blocks = {k[0] for k in UPSTREAM_CORNERS}
    assert len(UPSTREAM_CORNERS) >= 3
    assert yaws >= {0.0} and len([y for y in yaws if y % 90.0]) >= 2
    assert alts == {100.0, 125.0, 150.0}
    assert len(blocks) >= 2


@needs_rasters
def test_crop_reproduces_upstream_corners_over_the_rasters() -> None:
    """The rendered crop's corners are the pinned ones, not just the formula."""
    for (map_name, pose_xy, alt, yaw), want in UPSTREAM_CORNERS.items():
        oc = crop_ortho_observation(
            map_name=map_name,
            pose_xy=pose_xy,
            altitude_m=alt,
            yaw_deg=yaw,
            ground_z=float(GROUND_LEVEL[map_name]),
            rgbd_dir=RGBD_DIR,
        )
        np.testing.assert_allclose(
            np.asarray(oc["view_corners_xy"], dtype=float),
            np.asarray(want, dtype=float),
            atol=1e-9,
        )
        assert oc["fov_m"] == pytest.approx(
            2.0 * (float(alt) - float(GROUND_LEVEL[map_name]))
        )


@needs_rasters
def test_delivered_pixels_over_the_start_band() -> None:
    """Native span per altitude, and the model input every one normalises to."""
    for alt, want_px in DELIVERED_PX.items():
        oc = crop_ortho_observation(
            map_name="birmingham_block_1",
            pose_xy=(207.6, 600.0),
            altitude_m=alt,
            yaw_deg=0.0,
            ground_z=float(GROUND_LEVEL["birmingham_block_1"]),
            rgbd_dir=RGBD_DIR,
        )
        rgb = oc["rgb"]
        assert rgb.shape[:2] == (want_px, want_px), (alt, rgb.shape)
        # A native pixel is 0.1 m of ground until the crop's own cap binds.
        assert want_px == min(round(oc["fov_m"] * 10.0), 2048)
        frame = resample_to_model_input(rgb, MODEL_INPUT_PX)
        assert frame.shape[:2] == (MODEL_INPUT_PX, MODEL_INPUT_PX)
