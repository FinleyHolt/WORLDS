"""A recorded sortie's camera frames, each posed where the aircraft was.

The aircraft's recorder writes one ``sensors.mcap`` per sortie: the camera's
JPEGs (``/camera/image_raw/compressed``, ROS 2 ``CompressedImage``), the
receiver's fixes (``/gnss/pvt``, JSON with ``lat``, ``lon`` and
``altitudeMslMeters``) and the attitude (``/nav/attitude``, JSON with
``heading_deg``), all on the receiver's UTC clock. :class:`Recording` reads
the frames taken in the air and poses each one by the fix and the heading
nearest it in time, in the bake's local frame (``x, y`` through the bake's
georef; ``z`` the fix's MSL height, which is the Roble bake's datum). The
twin's ``--recording`` serves the frame nearest each stop.

A file the recorder never closed (the aircraft powered off first) reads up
to its last whole record. Reading needs the ``flight`` extra
(``pip install -e '.[flight]'``: ``mcap`` and ``pyproj``).
"""

from __future__ import annotations

import bisect
import datetime as dt
import io
import json
import logging
import math
import struct
from pathlib import Path

import numpy as np

from benchmarks.citynav.paths import tile_stem
from worlds.perception.ortho.ground_level import GROUND_LEVEL

log = logging.getLogger(__name__)

CAMERA, FIX, ATTITUDE = "/camera/image_raw/compressed", "/gnss/pvt", "/nav/attitude"
#: A frame counts as taken in the air this far above the block's ground.
AIRBORNE_M = 5.0


def jpeg_of(cdr: bytes) -> bytes:
    """The ``data`` of a little-endian CDR ``sensor_msgs/CompressedImage``:
    after the 4-byte encapsulation header and the stamp come two strings
    (``frame_id``, ``format``), each a length and padded to 4, then the bytes."""
    o = 4 + 8
    for _ in range(2):
        o += 4 + int.from_bytes(cdr[o:o + 4], "little")
        o += -(o - 4) % 4
    n = int.from_bytes(cdr[o:o + 4], "little")
    return bytes(cdr[o + 4:o + 4 + n])


def _nearest(times: list[int], t: int) -> int:
    i = bisect.bisect_left(times, t)
    return min((j for j in (i - 1, i) if 0 <= j < len(times)), key=lambda j: abs(times[j] - t))


class Recording:
    """Every frame the sortie took above :data:`AIRBORNE_M`, posed."""

    def __init__(self, path: str | Path, map_name: str) -> None:
        from mcap.exceptions import McapError
        from mcap.reader import NonSeekingReader
        from pyproj import Transformer

        geo = json.loads(Path(f"{tile_stem(map_name)}_meta.json").read_text())["georef"]
        to_utm = Transformer.from_crs("EPSG:4326", f"EPSG:{int(geo['crs_utm_epsg'])}", always_xy=True)
        floor = float(GROUND_LEVEL.get(map_name, 0.0))
        fixes: list[tuple[int, float, float, float]] = []
        headings: list[tuple[int, float]] = []
        frames: list[tuple[int, int, bytes]] = []
        taken = 0
        with Path(path).open("rb") as fh:
            try:
                for _schema, channel, msg in NonSeekingReader(fh).iter_messages(
                        topics=[CAMERA, FIX, ATTITUDE], log_time_order=False):
                    if channel.topic == FIX:
                        d = json.loads(msg.data)
                        if None not in (d.get("lat"), d.get("lon"), d.get("altitudeMslMeters")):
                            e, n = to_utm.transform(d["lon"], d["lat"])
                            fixes.append((msg.log_time, e - float(geo["origin_e"]), n - float(geo["origin_n"]),
                                          float(d["altitudeMslMeters"])))
                    elif channel.topic == ATTITUDE:
                        headings.append((msg.log_time, float(json.loads(msg.data)["heading_deg"])))
                    else:
                        taken += 1
                        if fixes and fixes[-1][3] > floor + AIRBORNE_M:
                            # Kept only while the latest fix is in the air; posed below.
                            frames.append((msg.log_time, msg.sequence, bytes(msg.data)))
            except (McapError, struct.error):  # a torn file ends at its last whole record
                pass
        if not fixes or not headings:
            raise ValueError(f"{path}: no fix or no attitude to pose a frame by")
        fixes.sort()
        headings.sort()
        fix_t, head_t = [f[0] for f in fixes], [h[0] for h in headings]
        self.frames = []
        for t, seq, cdr in frames:
            _t, x, y, z = fixes[_nearest(fix_t, t)]
            if z > floor + AIRBORNE_M:
                self.frames.append((t, seq, cdr, x, y, z, headings[_nearest(head_t, t)][1]))
        if not self.frames:
            raise ValueError(f"{path}: no frame taken above {AIRBORNE_M} m")
        log.info("recording %s: %d of %d frames taken in the air, posed from %d fixes and %d headings",
                 path, len(self.frames), taken, len(fixes), len(headings))

    def nearest(self, xy: tuple[float, float]) -> tuple[np.ndarray, dict[str, float], dict]:
        """The frame whose pose is nearest ``xy``: its pixels, its pose, and
        the row ``frames.jsonl`` records (sequence, UTC, pose, offset)."""
        from PIL import Image

        t, seq, cdr, x, y, z, heading = min(self.frames, key=lambda f: math.hypot(f[3] - xy[0], f[4] - xy[1]))
        rgb = np.asarray(Image.open(io.BytesIO(jpeg_of(cdr))).convert("RGB"))
        utc = dt.datetime.fromtimestamp(t / 1e9, dt.UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        seen = {"seq": seq, "utc": utc, "pose_xy": [x, y], "altitude_m": z, "heading_deg": heading,
                "offset_m": round(math.hypot(x - xy[0], y - xy[1]), 2)}
        return rgb, {"x": x, "y": y, "z": z, "heading_deg": heading}, seen
