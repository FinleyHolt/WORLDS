"""A placed object in the twin: the Flight 4 fixture.

The paper's fourth flight finds a car that is in no prior. The 2024
county ortho holds no such car in that lot, so the twin gets one the way
the flight day does: a car is parked there (the field day's is a red SUV,
parked where the operator chooses and named in the prompt they edit at
the console). This copies a white SUV's pixels from the same ortho, tints
its body (the bright, unsaturated pixels; windows and shadow keep their
own tone), and pastes the ellipse inscribed in the box into an empty
stall, so the stall's own pavement stays. The result is a sibling raster
set the runs point at through ``SEARCH_CITYNAV_RGBD_DIR``; the PX4 sim
mounts the same PNG as its ground texture, so both layers see one fixture.

    python -m benchmarks.flight.prop --from 1321.5,144.5 --to 1310,155 --colour red

The run manifest stamps the raster dir, so a row says which twin it flew.
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import numpy as np

from worlds.bench.paths import CITYNAV_NATIVE_RGBD_DIR

log = logging.getLogger(__name__)


def _box_px(x_m: float, y_m: float, box_m: tuple[float, float], *, ppm: float, y_max: float, w: int, h: int):
    half_w, half_h = box_m[0] / 2.0, box_m[1] / 2.0
    c0 = int(round((x_m - half_w) * ppm)); c1 = int(round((x_m + half_w) * ppm))
    r0 = int(round((y_max - (y_m + half_h)) * ppm)); r1 = int(round((y_max - (y_m - half_h)) * ppm))
    if not (0 <= r0 < r1 <= h and 0 <= c0 < c1 <= w):
        raise ValueError(f"box at ({x_m}, {y_m}) leaves the raster")
    return r0, r1, c0, c1


#: What a white body becomes, per colour: the channel gains a tint applies.
COLOURS: dict[str, tuple[float, float, float]] = {
    "yellow": (1.0, 0.86, 0.22),
    "red": (1.0, 0.30, 0.30),
    "blue": (0.30, 0.45, 1.0),
}


def tint(patch: np.ndarray, *, rgb_gain: tuple[float, float, float], min_value: float, max_saturation: float) -> np.ndarray:
    """Scale the channels of the bright, unsaturated pixels: a white body
    turns the gain's colour, everything darker or already coloured stays."""
    import cv2  # noqa: PLC0415

    hsv = cv2.cvtColor(np.ascontiguousarray(patch), cv2.COLOR_RGB2HSV)
    body = (hsv[..., 2] >= int(min_value * 255)) & (hsv[..., 1] <= int(max_saturation * 255))
    out = patch.astype(np.float32)
    out[body] = np.clip(out[body] * np.asarray(rgb_gain, dtype=np.float32), 0, 255)
    return out.astype(np.uint8)


def place(
    rgbd_dir: Path,
    out_dir: Path,
    map_name: str,
    *,
    src_xy: tuple[float, float],
    dst_xy: tuple[float, float],
    box_m: tuple[float, float] = (5.4, 2.8),
    rgb_gain: tuple[float, float, float] = COLOURS["red"],
    min_value: float = 0.7,
    max_saturation: float = 0.25,
) -> Path:
    """Write ``<out_dir>/<map>.png`` with the tinted car at ``dst_xy``;
    the height raster is linked beside it unchanged."""
    import rasterio  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    Image.MAX_IMAGE_PIXELS = None
    src_png = rgbd_dir / f"{map_name}.png"
    src_tif = rgbd_dir / f"{map_name}.tif"
    with rasterio.open(src_tif) as ds:
        ppm = 1.0 / abs(float(ds.transform.a))
        y_max = float(ds.bounds.top)
    rgb = np.asarray(Image.open(src_png).convert("RGB")).copy()
    h, w = rgb.shape[:2]
    sr0, sr1, sc0, sc1 = _box_px(src_xy[0], src_xy[1], box_m, ppm=ppm, y_max=y_max, w=w, h=h)
    dr0, dr1, dc0, dc1 = _box_px(dst_xy[0], dst_xy[1], box_m, ppm=ppm, y_max=y_max, w=w, h=h)
    patch = tint(rgb[sr0:sr1, sc0:sc1], rgb_gain=rgb_gain, min_value=min_value, max_saturation=max_saturation)
    ph, pw = patch.shape[:2]
    # Only the body travels: the ellipse inscribed in the box covers a
    # car and leaves the box's corners, the stall's own pavement, in place.
    yy, xx = np.mgrid[0:ph, 0:pw]
    body = ((yy - (ph - 1) / 2.0) / (ph / 2.0)) ** 2 + ((xx - (pw - 1) / 2.0) / (pw / 2.0)) ** 2 <= 1.0
    dst = rgb[dr0:dr0 + ph, dc0:dc0 + pw]
    dst[body] = patch[body]
    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / f"{map_name}.png"
    Image.fromarray(rgb).save(out_png)
    out_tif = out_dir / f"{map_name}.tif"
    if out_tif.is_symlink() or out_tif.exists():
        out_tif.unlink()
    # Relative, so the set survives an rsync to a site with another home.
    os.symlink(os.path.relpath(src_tif.resolve(), out_dir.resolve()), out_tif)
    log.info("placed a %s m car from %s at %s -> %s", box_m, src_xy, dst_xy, out_png)
    return out_png


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--map", default="stanford_block_0")
    ap.add_argument("--rgbd-dir", default=str(CITYNAV_NATIVE_RGBD_DIR))
    ap.add_argument("--out-dir", default=None, help="default <rgbd-dir>_props")
    ap.add_argument("--from", dest="src", default="1321.5,144.5", help="a white car to copy, tile-local x,y")
    ap.add_argument("--to", dest="dst", default="1310,155", help="the empty stall, tile-local x,y")
    ap.add_argument("--box", default="5.4,2.8", help="copied box, metres, east by north; the body is its inscribed ellipse")
    ap.add_argument("--colour", choices=sorted(COLOURS), default="red",
                    help="the parked car's colour: red is the field day's SUV")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    rgbd_dir = Path(args.rgbd_dir)
    out_dir = Path(args.out_dir) if args.out_dir else rgbd_dir.with_name(rgbd_dir.name + "_props")
    src = tuple(float(v) for v in args.src.split(","))
    dst = tuple(float(v) for v in args.dst.split(","))
    box = tuple(float(v) for v in args.box.split(","))
    out = place(rgbd_dir, out_dir, args.map, src_xy=src, dst_xy=dst, box_m=box, rgb_gain=COLOURS[args.colour])
    print(f"SEARCH_CITYNAV_RGBD_DIR={out.parent}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
