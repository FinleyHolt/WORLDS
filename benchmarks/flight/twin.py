"""The paper's flights over the ortho twin, flown by a kinematic vehicle.

The vehicle flies each leg at cruise on a simulated clock and observes the
ortho at the pose it reaches, so the method runs exactly as it will on the
aircraft, including a revision that lands mid-leg: the vehicle is
interrupted where it is, the harness recompiles from that pose, and the
next leg is the new tour's first stop.

    python -m benchmarks.flight.twin --set stanford_paper            # the three flights, back to back
    python -m benchmarks.flight.twin --mission stanford_paper:0      # one row alone (0-based)
    python -m benchmarks.flight.twin --instruction "..." --map roble_block_0 --start 1204,395

``--tasking TEXT`` revises a mission's instruction ``--tasking-at`` seconds
into its flight. ``--frames DIR``
observes with a recorded sortie's posed frames instead of the ortho (the
``geo.txt`` the sortie's geotagger writes beside the JPEGs):
the frame nearest each stop, at the frame's own pose. Rows land under
``--out-root``, and the twin's last line says how to read them.

``--frames`` poses each frame through the bake's georef with ``pyproj``,
which ``environment.lock.yml`` does not carry (it is the ``flight`` extra in
``pyproject.toml``). Install it into the env first, one line::

    pip install 'pyproj>=3.6'
"""

from __future__ import annotations

import argparse
import functools
import json
import logging
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from benchmarks.flight.harness import FlightHarness, Tour, bearing_deg, unloadable_block_line
from benchmarks.citynav.episodes import EPISODES_JSONL
from benchmarks.citynav.paths import REPO_ROOT, load_env, require_checkout, tile_stem
from worlds.search.reasoning.errors import BlockAssetError

log = logging.getLogger(__name__)


@dataclass
class KinematicVehicle:
    """A point that flies straight legs at cruise on its own clock."""

    xy: tuple[float, float]
    z: float
    heading_deg: float = 0.0
    speed_mps: float = 5.0
    t: float = 0.0

    def pose(self) -> dict[str, float]:
        return {"x": self.xy[0], "y": self.xy[1], "z": self.z, "heading_deg": self.heading_deg}

    def fly_to(self, xy: tuple[float, float], z: float, heading_deg: float, *, until: float | None = None) -> bool:
        """Fly the leg; ``False`` when ``until`` (a clock time) interrupts it.

        Interrupted, the vehicle is where the leg had reached at ``until``,
        facing along it; arrived, it is at the stop, at its height, facing
        as the stop asks.
        """
        d = math.hypot(xy[0] - self.xy[0], xy[1] - self.xy[1])
        leg_s = d / self.speed_mps if self.speed_mps > 0 else 0.0
        along = bearing_deg(self.xy, xy) if d > 0 else self.heading_deg
        if until is not None and leg_s > 0 and until < self.t + leg_s:
            f = max(0.0, (until - self.t) / leg_s)
            self.xy = (self.xy[0] + f * (xy[0] - self.xy[0]), self.xy[1] + f * (xy[1] - self.xy[1]))
            self.z = self.z + f * (z - self.z)
            self.heading_deg = along
            self.t = until
            return False
        self.xy = (float(xy[0]), float(xy[1]))
        self.z = float(z)
        self.heading_deg = float(heading_deg)
        self.t += leg_s
        return True


class FrameStore:
    """A recorded sortie's posed frames, the nearest one served per stop."""

    def __init__(self, frames_dir: Path, map_name: str) -> None:
        from pyproj import Transformer

        meta = json.loads(Path(f"{tile_stem(map_name)}_meta.json").read_text())
        geo = meta["georef"]
        to_utm = Transformer.from_crs("EPSG:4326", f"EPSG:{int(geo['crs_utm_epsg'])}", always_xy=True)
        self.dir = Path(frames_dir)
        self.rows: list[tuple[str, float, float, float, float]] = []
        for line in (self.dir / "geo.txt").read_text().splitlines()[1:]:
            parts = line.split()
            if len(parts) < 5:
                continue
            name, lon, lat, alt, yaw = parts[0], float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
            e, n = to_utm.transform(lon, lat)
            self.rows.append((name, e - float(geo["origin_e"]), n - float(geo["origin_n"]), alt, yaw))
        if not self.rows:
            raise ValueError(f"no posed frame in {self.dir / 'geo.txt'}")

    def nearest(self, xy: tuple[float, float]) -> tuple[np.ndarray, dict[str, float], float]:
        from PIL import Image

        name, x, y, z, yaw = min(self.rows, key=lambda r: math.hypot(r[1] - xy[0], r[2] - xy[1]))
        rgb = np.asarray(Image.open(self.dir / name).convert("RGB"))
        return rgb, {"x": x, "y": y, "z": z, "heading_deg": yaw}, math.hypot(x - xy[0], y - xy[1])


def fly_one(
    harness: FlightHarness,
    entry: dict,
    *,
    taskings: list[tuple[float, str]],
    frames: FrameStore | None = None,
    speed_mps: float = 5.0,
    hold_s: float = 3.0,
    resume_from: str | None = None,
) -> dict:
    """Fly one mission to its row: start, legs, stops, revisions, commit.
    ``resume_from`` restores a prior run's compile (:meth:`FlightHarness.resume`)."""
    open_mission = harness.start if resume_from is None else functools.partial(
        harness.resume, resume_from)
    tour: Tour = open_mission(
        instruction=entry["instruction"], map_name=entry["map"],
        start_xy=tuple(entry["start_xy"]), episode_id=entry.get("episode_id"),
        target_xy=tuple(entry["target_xy"]) if entry.get("target_xy") else None,
    )
    m = harness.mission
    veh = KinematicVehicle(xy=tuple(entry["start_xy"]), z=float(m.state.altitude_m), speed_mps=speed_mps)
    pending = sorted(taskings)
    while True:
        while pending and pending[0][0] <= veh.t:
            _t, text = pending.pop(0)
            new = harness.tasking(text, veh.pose())
            if new is not None:
                tour = new
        if not tour.stops:
            return harness.end("no_tour", veh.pose())
        stop = tour.stops[0]
        until = pending[0][0] if pending else None
        if not veh.fly_to(stop.xy, stop.z, stop.heading_deg, until=until):
            _t, text = pending.pop(0)
            log.info("t=%.0f s: revision mid-leg at %s", veh.t, veh.pose())
            new = harness.tasking(text, veh.pose())
            if new is not None:
                tour = new
            continue
        veh.t += hold_s
        frame = None
        pose = veh.pose()
        if frames is not None:
            frame, pose, off = frames.nearest(veh.xy)
            log.info("stop %s: recorded frame %.1f m from the stop", stop.stop_id, off)
        decision = harness.at_stop(stop.stop_id, pose, frame)
        if decision.kind in ("next", "tour"):
            tour = decision.tour
        elif decision.kind == "commit":
            veh.fly_to(decision.xy, veh.z, bearing_deg(veh.xy, decision.xy))
            return harness.end("commit", veh.pose())
        else:
            return decision.row


def _entries(harness: FlightHarness, args) -> list[dict]:
    if args.instruction:
        x, y = (float(v) for v in args.start.split(","))
        return [{"instruction": args.instruction, "map": args.map, "start_xy": [x, y],
                 "episode_id": None, "target_xy": None}]
    if args.mission:
        split, idx = args.mission.rsplit(":", 1)
        if split != harness.split:
            raise SystemExit(f"--mission names split {split!r}; the harness was built on {harness.split!r}")
        return [harness.catalog[int(idx)]]
    return list(harness.catalog)


def _read_it(args, out_root: Path) -> str:
    """How to read what was flown: ``run_report``, with ``--allow-partial``
    for one row of the set; an ad-hoc mission has no target to score."""
    if args.instruction:
        return f"ad-hoc mission: no target, unscored; its row is in {out_root / EPISODES_JSONL}"
    partial = " --allow-partial" if args.mission else ""
    return f"read it: python -m benchmarks.citynav.analysis.run_report {out_root}{partial}"


def main(argv: list[str] | None = None) -> int:
    require_checkout()
    load_env()
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    # The repo's, wherever the twin starts.
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "stanford.yaml"))
    ap.add_argument("--out-root", default=None, help="default output/flight/<stamp>_<set>")
    ap.add_argument("--set", default="stanford_paper", help="the mission set (a split name)")
    ap.add_argument("--mission", default=None, help="one row of the set: SET:INDEX")
    ap.add_argument("--instruction", default=None)
    ap.add_argument("--map", default="roble_block_0")
    ap.add_argument("--start", default="786,792", help="launch xy, tile-local metres")
    ap.add_argument("--tasking", default=None, help="a revised instruction, spoken at --tasking-at")
    ap.add_argument("--tasking-at", type=float, default=30.0, help="seconds into the flight")
    ap.add_argument("--frames", default=None,
                    help="posed frames dir (geo.txt) to observe with; needs pyproj (pip install 'pyproj>=3.6')")
    ap.add_argument("--resume-from", default=None,
                    help="a prior run's workdir: restore its compile instead of making one")
    ap.add_argument("--speed", type=float, default=5.0, help="cruise, m/s")
    ap.add_argument("--hold", type=float, default=3.0, help="settle at each stop, s")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-5s %(name)s: %(message)s")
    out_root = Path(args.out_root) if args.out_root else (
        REPO_ROOT / "output" / "flight" / f"{time.strftime('%Y%m%d_%H%M%S')}_{args.set}"
    )
    harness = FlightHarness(args.config, out_root, split=args.set)
    frames = FrameStore(Path(args.frames), args.map) if args.frames else None
    for entry in _entries(harness, args):
        taskings = [(args.tasking_at, args.tasking)] if args.tasking else []
        try:
            row = fly_one(harness, entry, taskings=taskings, frames=frames, speed_mps=args.speed,
                          hold_s=args.hold, resume_from=args.resume_from)
        except BlockAssetError as exc:
            print(unloadable_block_line(exc), file=sys.stderr)
            return 1
        met = row.get("metrics") or {}
        print(
            f"{row.get('episode_id')}: commit={row.get('commit_fid')} via {row.get('commit_path')} "
            f"turns={met.get('turns')} stops={met.get('steps_taken')} "
            f"NE={met.get('NE')} SR={met.get('SR')} ended_by={met.get('ended_by')}",
            file=sys.stderr,
        )
    print(_read_it(args, out_root), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
