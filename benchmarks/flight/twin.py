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
into its flight; ``--followups FILE`` (``{episode_id: text}``) gives each
mission its own revision. ``--set`` takes a split name or a missions file's
path. Rows land under ``--out-root``, and the twin's last line says how to
read them.

``--recording sensors.mcap`` observes with a recorded sortie's frames
instead of the ortho (:mod:`benchmarks.flight.recording`): at each stop, the
frame covering it whose image centre met the ground nearest it, posed through the
sortie's ``--boresight`` file (the GNSS bias on the fix, the ground corners
under the solved mount and the airframe's attitude) and registered on the
map's ``--ortho`` (:mod:`benchmarks.flight.registration`), through the same
:meth:`~benchmarks.flight.harness.FlightHarness.at_stop` a station calls;
each frame served is a row of the mission's ``frames.jsonl``. A stop no frame
covers, and no frame looked within ``--max-offset`` metres of, ends the mission there
(``ended_by: unimaged``), and the Judge answers on what the stops before it
saw. Replaying the paper's sortie over the ``stanford_paper`` set with the
code in this tree::

    SEARCH_CITYNAV_TILES=tiles/roble_v1 python -m benchmarks.flight.twin \\
        --recording SORTIE/recording/sensors.mcap --boresight SORTIE/recording/boresight.json \\
        --ortho ROBLE_ORTHO.png --out-root output/flight/asflown

``--recording`` needs the ``flight`` extra's two packages, which the lock does
not carry: ``pip install 'mcap>=1.1' 'pyproj>=3.6'``.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from benchmarks.flight.harness import FlightHarness, Tour, bearing_deg, unloadable_block_line
from benchmarks.flight.recording import Boresight, Recording
from benchmarks.flight.registration import MapOrtho
from benchmarks.citynav.episodes import EPISODES_JSONL
from benchmarks.citynav.paths import REPO_ROOT, load_env, require_checkout
from worlds.search.reasoning.errors import BlockAssetError

log = logging.getLogger(__name__)

#: How far a stop no frame covers may lie from where the nearest recorded
#: frame looked and still be observed with it: the bench's success ring.
MAX_OFFSET_M = 20.0


@dataclass
class KinematicVehicle:
    """A point that flies straight legs at cruise on its own clock."""

    xy: tuple[float, float]
    z: float
    speed_mps: float
    heading_deg: float = 0.0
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


def fly_one(
    harness: FlightHarness,
    entry: dict,
    *,
    taskings: list[tuple[float, str]],
    frames: Recording | None = None,
    max_offset_m: float = MAX_OFFSET_M,
    speed_mps: float,
    hold_s: float,
) -> dict:
    """Fly one mission to its row: start, legs, stops, revisions, commit."""
    tour: Tour = harness.start(
        instruction=entry["instruction"], map_name=entry["map"],
        start_xy=tuple(entry["start_xy"]), episode_id=entry.get("episode_id"),
        target_xy=tuple(entry["target_xy"]) if entry.get("target_xy") else None,
    )
    m = harness.mission
    veh = KinematicVehicle(xy=tuple(entry["start_xy"]), z=float(m.state.altitude_m), speed_mps=speed_mps)
    pending = sorted(taskings)

    def transit(xy: tuple[float, float]) -> dict[str, float]:
        # A commit the forced Judge makes at the end gets the same final transit a stop-time commit does.
        veh.fly_to(xy, veh.z, bearing_deg(veh.xy, xy))
        return veh.pose()

    while True:
        while pending and pending[0][0] <= veh.t:
            _t, text = pending.pop(0)
            new = harness.tasking(text, veh.pose())
            if new is not None:
                tour = new
        if not tour.stops:
            return harness.end("no_tour", veh.pose(), transit=transit)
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
        frame = corners = None
        pose = veh.pose()
        if frames is not None:
            frame, pose, seen = frames.nearest(veh.xy)
            if not seen["covers"] and seen["offset_m"] > max_offset_m:
                log.warning("stop %s: no recorded frame covers it and the nearest looked %.1f m off; ending unimaged",
                            stop.stop_id, seen["offset_m"])
                return harness.end("unimaged", veh.pose(), transit=transit)
            with (harness.mission.workdir / "frames.jsonl").open("a") as fh:
                fh.write(json.dumps({"at": stop.stop_id, **seen}) + "\n")
            corners = seen["corners_xy"]
        try:
            decision = harness.at_stop(stop.stop_id, pose, frame, corners)
        except BlockAssetError:
            raise
        except Exception:
            if harness.mission is None:  # its forced Judge failed: the mission closed with no row
                raise
            # As a station hears it: the stop is consumed, and the vehicle flies on.
            log.exception("at_stop %s failed; flying on", stop.stop_id)
            tour = harness.remaining()
            if not tour.stops:
                return harness.end("commit", veh.pose(), transit=transit)
            continue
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
    ap.add_argument("--set", default="stanford_paper", help="the mission set: a split name or a missions file")
    ap.add_argument("--mission", default=None, help="one row of the set: SET:INDEX")
    ap.add_argument("--instruction", default=None)
    ap.add_argument("--map", default="roble_block_0")
    ap.add_argument("--start", default="786,792", help="launch xy, tile-local metres")
    ap.add_argument("--tasking", default=None, help="a revised instruction, spoken at --tasking-at")
    ap.add_argument("--tasking-at", type=float, default=30.0, help="seconds into the flight")
    ap.add_argument("--followups", default=None, help="JSON {episode_id: revised instruction}")
    ap.add_argument("--recording", default=None,
                    help="a sortie's sensors.mcap to observe with; needs the flight extra")
    ap.add_argument("--boresight", default=None,
                    help="the sortie's boresight.json (camera, mount, GNSS bias) to pose its frames through")
    ap.add_argument("--ortho", default=None,
                    help="the map's ortho over the bake's bounds, each served frame is registered on")
    ap.add_argument("--max-offset", type=float, default=MAX_OFFSET_M,
                    help="metres from a stop no frame covers to where the nearest recorded frame looked, past which the stop is unimaged")
    ap.add_argument("--speed", type=float, default=5.0, help="cruise, m/s")
    ap.add_argument("--hold", type=float, default=3.0, help="settle at each stop, s")
    args = ap.parse_args(argv)
    if args.recording and not (args.boresight and args.ortho):
        ap.error("--recording needs the sortie's --boresight and the map's --ortho")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-5s %(name)s: %(message)s")
    out_root = Path(args.out_root) if args.out_root else (
        REPO_ROOT / "output" / "flight" / f"{time.strftime('%Y%m%d_%H%M%S')}_{Path(args.set).stem}"
    )
    harness = FlightHarness(args.config, out_root, split=args.set)
    followups = json.loads(Path(args.followups).read_text()) if args.followups else {}
    entries = _entries(harness, args)
    try:
        frames = Recording(args.recording, entries[0]["map"], Boresight.load(args.boresight),
                           MapOrtho(args.ortho, entries[0]["map"])) if args.recording else None
    except BlockAssetError as exc:
        print(unloadable_block_line(exc), file=sys.stderr)
        return 1
    for entry in entries:
        text = followups.get(entry.get("episode_id")) or args.tasking
        try:
            row = fly_one(harness, entry, taskings=[(args.tasking_at, text)] if text else [], frames=frames,
                          max_offset_m=args.max_offset, speed_mps=args.speed,
                          hold_s=args.hold)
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
