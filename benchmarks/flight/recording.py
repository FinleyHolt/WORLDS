"""A recorded sortie's camera frames, each posed through the sortie's calibration.

The aircraft's recorder writes one ``sensors.mcap`` per sortie: the camera's
JPEGs (``/camera/image_raw/compressed``, ROS 2 ``CompressedImage``), the
receiver's fixes (``/gnss/pvt``, JSON with ``lat``, ``lon`` and
``altitudeMslMeters``) and the attitude (``/nav/attitude``, JSON with
``heading_deg``, ``roll_deg`` and ``pitch_deg``), all on the receiver's UTC
clock. :class:`Recording` reads the frames taken in the air and poses each one
by the fix and the attitude nearest it in time, in the bake's local frame
(``x, y`` through the bake's georef; ``z`` the fix's MSL height, which is the
Roble bake's datum).

:func:`posed_frame` is the station's chain for one frame, through the
sortie's calibration (:class:`Boresight`, the solve's ``boresight.json``):
the camera at the fix plus the solved GNSS bias, and the frame's ground
corners where its corner pixels meet flat ground at the block's floor,
under the solved mount angles, the airframe's roll and pitch and the
heading. The harness rectifies the frame north-up by the perspective those
corners give (:func:`~worlds.perception.frame_observation.live_observation`).
The twin's ``--recording`` serves, of the frames whose ground footprint
covers each stop, the one that looked nearest it (its image centre met the
ground there, asking where a frame looked, not where its camera was), and
the nearest-looking frame when none covers it, registered first on the
map's ortho (:class:`~benchmarks.flight.registration.MapOrtho`) as the
station's corrector registered it: the shift is added to the camera's
position, and a frame the map refuses takes the shift of the registered
frame nearest it in time within :data:`NEAREST_S` (60 s), else is served
unshifted.

A file the recorder never closed (the aircraft powered off first) reads up
to its last whole record. Reading needs the ``flight`` extra
(``pip install 'mcap>=1.1' 'pyproj>=3.6'``).
"""

from __future__ import annotations

import bisect
import datetime as dt
import io
import json
import logging
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from benchmarks.citynav.paths import tile_stem
from worlds.perception.ortho.ground_level import GROUND_LEVEL
from worlds.search.reasoning.errors import BlockAssetError

if TYPE_CHECKING:
    from benchmarks.flight.registration import MapOrtho

log = logging.getLogger(__name__)

CAMERA, FIX, ATTITUDE = "/camera/image_raw/compressed", "/gnss/pvt", "/nav/attitude"
#: A frame counts as taken in the air this far above the block's ground.
AIRBORNE_M = 5.0
#: A frame the map refuses takes the shift of the registered frame nearest it
#: in time, within this many seconds: the station's pose graph's node age.
NEAREST_S = 60.0


def block_meta(map_name: str) -> dict:
    """The block's bake meta (its georef and bounds); a meta that is missing
    or unreadable raises ``BlockAssetError``."""
    try:
        return json.loads(Path(f"{tile_stem(map_name)}_meta.json").read_text())
    except (OSError, ValueError) as exc:
        raise BlockAssetError(f"{map_name}: {exc}") from exc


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


@dataclass(frozen=True)
class Boresight:
    """A sortie's calibration, as ``boresight.json`` carries it: the
    rectified camera's fields of view, its mount (``mount_pitch_deg``
    positive down, 90 is nadir; ``mount_roll_deg`` positive right side
    down), ``world_yaw_deg`` added to every heading, and the solve's GNSS
    bias and timing offset."""

    hfov_deg: float
    vfov_deg: float
    mount_pitch_deg: float = 90.0
    mount_roll_deg: float = 0.0
    world_yaw_deg: float = 0.0
    gnss_bias_e_m: float = 0.0
    gnss_bias_n_m: float = 0.0
    time_offset_s: float = 0.0

    @classmethod
    def load(cls, path: str | Path) -> "Boresight":
        doc = json.loads(Path(path).read_text())
        sensor, chain = doc["sensor"], doc["nav_chain"]
        return cls(
            hfov_deg=float(sensor["hfov_deg"]), vfov_deg=float(sensor["vfov_deg"]),
            **{k: float(sensor[k]) for k in ("mount_pitch_deg", "mount_roll_deg", "world_yaw_deg") if k in sensor},
            **{k: float(chain[k]) for k in ("gnss_bias_e_m", "gnss_bias_n_m", "time_offset_s") if k in chain},
        )


def camera_to_enu(b: Boresight, *, heading_deg: float, roll_deg: float, pitch_deg: float) -> np.ndarray:
    """The rotation from the camera (+x right, +y down, +z out) to east,
    north, up: the solved mount, then the airframe's tilt (body +x forward,
    +y left, +z up; ``pitch_deg`` positive nose down), then the heading,
    clockwise from north."""
    pr, mr = math.radians(b.mount_pitch_deg), math.radians(b.mount_roll_deg)
    cp, sp = math.cos(pr), math.sin(pr)
    mount = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(mr), -math.sin(mr)], [0.0, math.sin(mr), math.cos(mr)]]) @ \
        np.array([[0.0, -sp, cp], [-1.0, 0.0, 0.0], [0.0, -cp, -sp]])
    r, p = math.radians(roll_deg), math.radians(pitch_deg)
    tilt = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(r), -math.sin(r)], [0.0, math.sin(r), math.cos(r)]]) @ \
        np.array([[math.cos(p), 0.0, math.sin(p)], [0.0, 1.0, 0.0], [-math.sin(p), 0.0, math.cos(p)]])
    y = math.radians(heading_deg)
    heading = np.array([[math.sin(y), -math.cos(y), 0.0], [math.cos(y), math.sin(y), 0.0], [0.0, 0.0, 1.0]])
    return heading @ tilt @ mount


def ground_corners(w: int, h: int, fx: float, fy: float, b: Boresight, *, xy: tuple[float, float],
                   agl_m: float, heading_deg: float, roll_deg: float, pitch_deg: float) -> list[tuple[float, float]]:
    """Where a pinhole frame's corner pixel centres ``[TL, TR, BR, BL]`` meet
    flat ground ``agl_m`` below the camera, through :func:`camera_to_enu`."""
    rot = camera_to_enu(b, heading_deg=heading_deg, roll_deg=roll_deg, pitch_deg=pitch_deg)
    out = []
    for u, v in ((0.5, 0.5), (w - 0.5, 0.5), (w - 0.5, h - 0.5), (0.5, h - 0.5)):
        east, north, up = rot @ np.array([(u - w / 2) / fx, (v - h / 2) / fy, 1.0])
        if up >= 0.0:
            raise ValueError("a frame corner looks at or above the horizon; no ground under it")
        t = agl_m / -up
        out.append((xy[0] + t * east, xy[1] + t * north))
    return out


def posed_frame(rgb: np.ndarray, *, x: float, y: float, msl: float, ground_z: float, heading_deg: float,
                roll_deg: float, pitch_deg: float, boresight: Boresight,
                ) -> tuple[np.ndarray, dict[str, float], list[tuple[float, float]]]:
    """One frame as the harness takes it: the pixels as the camera took
    them, the camera's pose (the fix plus the GNSS bias, at the camera's
    bearing), and where the frame's corner pixels meet the ground through
    the calibrated chain. ``roll_deg`` and ``pitch_deg`` are the receiver's
    (right wing down and nose up positive)."""
    b = boresight
    xy = (x + b.gnss_bias_e_m, y + b.gnss_bias_n_m)
    h, w = rgb.shape[:2]
    fx = w / (2.0 * math.tan(math.radians(b.hfov_deg) / 2.0))
    fy = h / (2.0 * math.tan(math.radians(b.vfov_deg) / 2.0))
    bearing = (float(heading_deg) + b.world_yaw_deg) % 360.0
    corners = ground_corners(w, h, fx, fy, b, xy=xy, agl_m=float(msl) - float(ground_z),
                             heading_deg=bearing, roll_deg=float(roll_deg), pitch_deg=-float(pitch_deg))
    return np.ascontiguousarray(rgb), {"x": xy[0], "y": xy[1], "z": float(msl), "heading_deg": bearing}, corners


def _nearest(times: list[int], t: int) -> int:
    i = bisect.bisect_left(times, t)
    return min((j for j in (i - 1, i) if 0 <= j < len(times)), key=lambda j: abs(times[j] - t))


class Recording:
    """Every frame the sortie took while the latest fix read before it in
    the file was above :data:`AIRBORNE_M` and whose nearest fix is too,
    posed through ``boresight`` and registered on ``ortho`` when served."""

    def __init__(self, path: str | Path, map_name: str, boresight: Boresight, ortho: MapOrtho) -> None:
        from mcap.exceptions import McapError
        from mcap.reader import NonSeekingReader
        from pyproj import Transformer

        geo = block_meta(map_name)["georef"]
        to_utm = Transformer.from_crs("EPSG:4326", f"EPSG:{int(geo['crs_utm_epsg'])}", always_xy=True)
        self.floor = float(GROUND_LEVEL.get(map_name, 0.0))
        self.boresight, self.ortho = boresight, ortho
        fixes: list[tuple[int, float, float, float]] = []
        attitudes: list[tuple[int, float, float, float]] = []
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
                        d = json.loads(msg.data)
                        attitudes.append((msg.log_time, float(d["heading_deg"]), float(d["roll_deg"]),
                                          float(d["pitch_deg"])))
                    else:
                        taken += 1
                        if fixes and fixes[-1][3] > self.floor + AIRBORNE_M:
                            # Kept only while the latest fix is in the air; posed below.
                            frames.append((msg.log_time, msg.sequence, bytes(msg.data)))
            except (McapError, struct.error):  # a torn file ends at its last whole record
                pass
        if not fixes or not attitudes:
            raise ValueError(f"{path}: no fix or no attitude to pose a frame by")
        fixes.sort()
        attitudes.sort()
        fix_t, att_t = [f[0] for f in fixes], [a[0] for a in attitudes]
        offset_ns = round(boresight.time_offset_s * 1e9)
        self.frames = []
        for t, seq, cdr in frames:
            _t, x, y, z = fixes[_nearest(fix_t, t + offset_ns)]
            if z > self.floor + AIRBORNE_M:
                _t, heading, roll, pitch = attitudes[_nearest(att_t, t + offset_ns)]
                self.frames.append((t, seq, cdr, x, y, z, heading, roll, pitch))
        if not self.frames:
            raise ValueError(f"{path}: no frame taken above {AIRBORNE_M} m")
        b = boresight
        #: Where each frame's image centre met the ground, through the calibrated chain.
        self.looks = []
        for _t, _seq, _cdr, x, y, z, heading, roll, pitch in self.frames:
            east, north, up = camera_to_enu(b, heading_deg=heading + b.world_yaw_deg, roll_deg=roll,
                                            pitch_deg=-pitch)[:, 2]
            reach = (z - self.floor) / -up if up < 0.0 else math.inf
            self.looks.append((x + b.gnss_bias_e_m + reach * east, y + b.gnss_bias_n_m + reach * north))
        #: Each frame's ground footprint through the same chain, before registration
        #: (None for a frame whose corners reach the horizon).
        from PIL import Image

        w, h = Image.open(io.BytesIO(jpeg_of(self.frames[0][2]))).size
        fx, fy = w / (2.0 * math.tan(math.radians(b.hfov_deg) / 2.0)), h / (2.0 * math.tan(math.radians(b.vfov_deg) / 2.0))
        self.footprints = []
        for _t, _seq, _cdr, x, y, z, heading, roll, pitch in self.frames:
            try:
                self.footprints.append(ground_corners(
                    w, h, fx, fy, b, xy=(x + b.gnss_bias_e_m, y + b.gnss_bias_n_m), agl_m=z - self.floor,
                    heading_deg=(heading + b.world_yaw_deg) % 360.0, roll_deg=roll, pitch_deg=-pitch))
            except ValueError:
                self.footprints.append(None)
        log.info("recording %s: %d of %d frames taken in the air, posed from %d fixes and %d attitudes",
                 path, len(self.frames), taken, len(fixes), len(attitudes))

    def _registered(self, i: int, rgb: np.ndarray | None = None) -> dict:
        """Frame ``i`` registered on the ortho at its calibrated chain's pose."""
        _t, _seq, cdr, x, y, z, heading, roll, pitch = self.frames[i]
        b = self.boresight
        return self.ortho.register(_decoded(cdr) if rgb is None else rgb, b,
                                   xy=(x + b.gnss_bias_e_m, y + b.gnss_bias_n_m), agl_m=z - self.floor,
                                   heading_deg=heading + b.world_yaw_deg, roll_deg=roll, pitch_deg=-pitch)

    def _nearest_registered(self, i: int) -> dict:
        """The shift of the frame nearest frame ``i`` in time, within
        :data:`NEAREST_S`, that registers; empty when none does."""
        t = self.frames[i][0]
        near = sorted((j for j, f in enumerate(self.frames) if j != i and abs(f[0] - t) <= NEAREST_S * 1e9),
                      key=lambda j: abs(self.frames[j][0] - t))
        for j in near:
            got = self._registered(j)
            if got["applied"]:
                return {"applied": True, "source": "nearest", "shift_e_m": got["shift_e_m"],
                        "shift_n_m": got["shift_n_m"], "nearest_seq": self.frames[j][1],
                        "nearest_s": round(abs(self.frames[j][0] - t) / 1e9, 2)}
        return {}

    def nearest(self, xy: tuple[float, float]) -> tuple[np.ndarray, dict[str, float], dict]:
        """Among the frames whose ground footprint covers ``xy`` (or, when
        none does, among all of them), the one whose image centre met the
        ground nearest ``xy``, registered on the ortho and posed by :func:`posed_frame` at the
        chain's pose plus the registration's shift: its pixels, its pose,
        and the row ``frames.jsonl`` records (sequence, UTC, attitude, pose,
        corners, registration, and the point it looked at before
        registration, which picked it, with that point's distance from
        ``xy``, and whether any frame's footprint covered ``xy``). A frame the map refuses takes the shift of the nearest
        registered frame within :data:`NEAREST_S` (``source: nearest``, its
        own refusal under ``measured``), else is served unshifted."""
        b = self.boresight
        covering = [k for k, c in enumerate(self.footprints) if c is not None and _inside(xy, c)]
        i = min(covering or range(len(self.frames)), key=lambda k: math.dist(self.looks[k], xy))
        t, seq, cdr, x, y, z, heading, roll, pitch = self.frames[i]
        rgb = _decoded(cdr)
        registration = self._registered(i, rgb)
        if registration["applied"]:
            registration["source"] = "measured"
        elif nearest := self._nearest_registered(i):
            registration = {**nearest, "measured": registration}
        if registration["applied"]:
            x, y = x + registration["shift_e_m"], y + registration["shift_n_m"]
        rgb, pose, corners = posed_frame(rgb, x=x, y=y, msl=z, ground_z=self.floor, heading_deg=heading,
                                         roll_deg=roll, pitch_deg=pitch, boresight=b)
        utc = dt.datetime.fromtimestamp(t / 1e9, dt.UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        seen = {"seq": seq, "utc": utc, "pose_xy": [pose["x"], pose["y"]], "altitude_m": z, "heading_deg": heading,
                "roll_deg": roll, "pitch_deg": pitch, "corners_xy": [list(c) for c in corners],
                "registration": registration, "look_xy": list(self.looks[i]),
                "offset_m": round(math.dist(self.looks[i], xy), 2), "covers": bool(covering)}
        return rgb, pose, seen


def _inside(xy: tuple[float, float], corners: list[tuple[float, float]]) -> bool:
    """Whether ``xy`` lies inside (or on) the convex footprint ``corners``, either winding."""
    signs = set()
    for (ax, ay), (bx, by) in zip(corners, corners[1:] + corners[:1]):
        cross = (bx - ax) * (xy[1] - ay) - (by - ay) * (xy[0] - ax)
        if cross:
            signs.add(cross > 0)
    return len(signs) <= 1


def _decoded(cdr: bytes) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(jpeg_of(cdr))).convert("RGB"))
