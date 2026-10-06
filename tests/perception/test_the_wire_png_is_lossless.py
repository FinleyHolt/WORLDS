"""The PNG a SAHI tile travels to SAM in decodes to the tile's own pixels.

``_png_wire_bytes`` encodes with OpenCV (BGR order, fast compression and
row filter); the server decodes with PIL as RGB. Whatever the encoder's
speed settings, the decoded tile is the RGB canvas pixel for pixel, so SAM
sees the frame the client cropped.
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image

from worlds.perception.sam.detect_client import _png_wire_bytes


def test_wire_png_is_lossless():
    rng = np.random.default_rng(0)
    y, x = np.mgrid[0:1008, 0:1008]
    tile = np.stack([(x * 0.2 + y * 0.1) % 256, (x * 0.05 + 60) % 256, (y * 0.25) % 256], axis=-1)
    tile = np.clip(tile.astype(int) + rng.integers(-8, 9, tile.shape), 0, 255).astype(np.uint8)
    tile[100:140, 200:260] = (200, 30, 30)  # a red car: a channel swap would show
    decoded = np.asarray(Image.open(io.BytesIO(_png_wire_bytes(tile))).convert("RGB"))
    assert np.array_equal(decoded, tile)
