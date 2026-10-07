"""Bbox-cropped, bit-packed, deflated pixel-mask records.

The SAM server's detection wire: a mask is stored as its bounding-box crop,
bit-packed one bit per pixel, then deflated::

    {
      "pixel_bbox_rcrc":  [r0, c0, r1, c1],   # absolute, INCLUSIVE
      "mask_shape":       [rows, cols],       # = [r1-r0+1, c1-c0+1]
      "mask_zpacked_b64": "<b64 of zlib(packbits(crop.ravel()))>",
    }

Bbox coordinates are absolute in the source image's pixel space. On one
CityNav step (38 detections, 2016x2016) this record is 10 KiB against 215 KiB
for a full-frame PNG per mask.
"""

from __future__ import annotations

import base64
import zlib

import numpy as np

from worlds.util.mask_region import mask_extent

# 9 would buy a further 3% for 4x the CPU.
_DEFLATE_LEVEL = 6


def encode_mask_record(mask) -> dict | None:
    """Encode a full-frame boolean mask as a record; ``None`` for an empty mask."""
    arr = np.asarray(mask, dtype=bool)
    extent = mask_extent(arr)
    if extent is None:
        return None
    r0, c0, r1, c1 = extent
    crop = arr[r0 : r1 + 1, c0 : c1 + 1]
    packed = np.packbits(crop.ravel()).tobytes()
    return {
        "pixel_bbox_rcrc": [r0, c0, r1, c1],
        "mask_shape": [int(crop.shape[0]), int(crop.shape[1])],
        "mask_zpacked_b64": base64.b64encode(
            zlib.compress(packed, _DEFLATE_LEVEL)
        ).decode("ascii"),
    }


def decode_mask_crop(record: dict) -> np.ndarray:
    """Decode a record back to its ``(rows, cols)`` bool crop."""
    rows, cols = (int(v) for v in record["mask_shape"])
    packed = zlib.decompress(base64.b64decode(record["mask_zpacked_b64"]))
    return (
        np.unpackbits(np.frombuffer(packed, dtype=np.uint8), count=rows * cols)
        .reshape((rows, cols))
        .astype(bool)
    )


def decode_mask_full(record: dict, shape: tuple[int, int]) -> np.ndarray:
    """Decode a record onto a full ``shape`` canvas at its recorded bbox,
    clipped to the canvas."""
    crop = decode_mask_crop(record)
    r0, c0, r1, c1 = (int(v) for v in record["pixel_bbox_rcrc"])
    full = np.zeros(shape, dtype=bool)
    r_end = min(r1 + 1, shape[0])
    c_end = min(c1 + 1, shape[1])
    if r_end > r0 and c_end > c0:
        full[r0:r_end, c0:c_end] = crop[: r_end - r0, : c_end - c0]
    return full


__all__ = ["decode_mask_crop", "decode_mask_full", "encode_mask_record"]
