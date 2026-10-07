"""The flight harness on stdin/stdout: how another process flies it.

A station that owns a vehicle (the ground station on the paper's PX4
quadrotor, or PX4 in the loop) runs this as a child and speaks
newline-delimited JSON:

    in   {"cmd": "catalog"}
    in   {"cmd": "start", "instruction": ..., "map": ..., "start_xy": [x, y],
          "altitude_m": z | null, "heading_deg": ..., "episode_id": ..., "target_xy": [x, y] | null}
    in   {"cmd": "tasking", "text": ..., "pose": {x, y, z, heading_deg}}
    in   {"cmd": "at_stop", "stop_id": ..., "pose": {...}, "frame": "<path.jpg>" | "frame_b64": "<base64>" | null,
          "frame_corners_xy": [[x, y], [x, y], [x, y], [x, y]] | null}   the frame's ground footprint [FL, FR, BR, BL], when the caller posed it
    in   {"cmd": "end", "reason": ..., "pose": {...} | null}
    in   {"cmd": "shutdown"}
    out  {"event": "ready", "pid", "config", "out_root", "split", "model"}   once, warm
    out  {"event": "catalog", "missions": [...]}
    out  {"event": "tour", "turn", "stops": [{stop_id, xy, z, heading_deg}], ...}   start, tasking, or the Judge's second pass
    out  {"event": "unchanged"}                       a tasking that repeats the instruction
    out  {"event": "next", "turn", "stops": [...]}    fly on
    out  {"event": "commit", "fid", "name", "xy", "commit_path"}   fly to xy and hold; then "end"
    out  {"event": "ended", "row": {...}}             the mission closed (after "end", or with no commit)
    out  {"event": "transcript", "kind", "said", ...}  as the harness says it
    out  {"event": "fatal", "cmd", "detail"}          the command failed; the mission may be gone
    out  {"event": "error", "detail"}                 a line that is not JSON, or an unknown cmd; the mission is untouched
    out  {"event": "bye"}                             after shutdown

Poses and stops are tile-local metres, ``z`` in the DSM's datum; the
station converts lon/lat and height above launch at its side. A frame is a
JPEG or PNG path the harness reads. stdout carries ONLY the protocol: the
process's own stdout is redirected to stderr for the life of the server,
so a library that prints cannot corrupt the stream.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys

import numpy as np

from benchmarks.flight.harness import FlightHarness, unloadable_block_line
from benchmarks.citynav.paths import REPO_ROOT, load_env, require_checkout
from worlds.search.reasoning.errors import BlockAssetError

log = logging.getLogger(__name__)


def _pose(d: dict) -> dict[str, float]:
    return {"x": float(d["x"]), "y": float(d["y"]), "z": d.get("z"), "heading_deg": d.get("heading_deg")}


def _frame(path: str) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(path).convert("RGB"))


def _frame_bytes(b64: str) -> np.ndarray:
    """A frame the caller sent inline (``frame_b64``), for a station that
    runs this harness over ssh with no shared disk."""
    import base64
    import io

    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB"))


def serve(harness: FlightHarness, inp, out) -> int:
    """Answer commands from ``inp`` on ``out`` until ``shutdown`` or EOF."""

    def emit(doc: dict) -> None:
        out.write(json.dumps(doc, default=str) + "\n")
        out.flush()

    harness.on_transcript = lambda row: emit({"event": "transcript", **row})
    emit({
        "event": "ready", "pid": os.getpid(), "config": str(harness.config_path),
        "out_root": str(harness.out_root), "split": harness.split, "model": harness.spec.model_id,
    })
    for line in inp:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except ValueError:
            emit({"event": "error", "detail": "not a JSON object"})
            continue
        cmd = req.get("cmd")
        try:
            if cmd == "catalog":
                emit({"event": "catalog", "missions": harness.catalog})
            elif cmd == "start":
                tour = harness.start(
                    instruction=req["instruction"], map_name=req["map"],
                    start_xy=(float(req["start_xy"][0]), float(req["start_xy"][1])),
                    altitude_m=req.get("altitude_m"), heading_deg=float(req.get("heading_deg") or 0.0),
                    episode_id=req.get("episode_id"),
                    target_xy=tuple(req["target_xy"]) if req.get("target_xy") else None,
                )
                m = harness.mission
                emit({"event": "tour", "mission_id": m.mission_id, "workdir": str(m.workdir), **tour.as_json()})
            elif cmd == "tasking":
                tour = harness.tasking(req["text"], _pose(req["pose"]) if req.get("pose") else None)
                emit({"event": "tour", **tour.as_json()} if tour is not None else {"event": "unchanged"})
            elif cmd == "at_stop":
                if req.get("frame_b64"):
                    frame = _frame_bytes(req["frame_b64"])
                elif req.get("frame"):
                    frame = _frame(req["frame"])
                else:
                    frame = None
                emit(harness.at_stop(req["stop_id"], _pose(req["pose"]), frame,
                                     frame_corners_xy=req.get("frame_corners_xy")).as_json())
            elif cmd == "end":
                row = harness.end(req.get("reason") or "commit", _pose(req["pose"]) if req.get("pose") else None)
                emit({"event": "ended", "row": row})
            elif cmd == "shutdown":
                emit({"event": "bye"})
                return 0
            else:
                emit({"event": "error", "detail": f"unknown cmd {cmd!r}"})
        except BlockAssetError as exc:
            emit({"event": "fatal", "cmd": cmd, "detail": unloadable_block_line(exc)})
        except Exception as exc:  # the station hears every failure by name
            log.exception("%s failed", cmd)
            emit({"event": "fatal", "cmd": cmd, "detail": f"{type(exc).__name__}: {exc}"})
    return 0


def main(argv: list[str] | None = None) -> int:
    require_checkout()
    load_env()
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    # The repo's, wherever the station starts the process.
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "stanford.yaml"),
                    help="run config YAML (default: configs/stanford.yaml)")
    ap.add_argument("--out-root", default=str(REPO_ROOT / "output" / "flight" / "station"),
                    help="where each mission's attempt and row land (default: output/flight/station)")
    ap.add_argument("--split", default="stanford_paper",
                    help="the mission set the catalog lists (default: stanford_paper)")
    args = ap.parse_args(argv)
    # The protocol owns the real stdout; everything else goes to stderr.
    protocol_out = sys.stdout
    sys.stdout = sys.stderr
    logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                        format="%(asctime)s %(levelname)-5s %(name)s: %(message)s")
    harness = FlightHarness(args.config, args.out_root, split=args.split)
    return serve(harness, sys.stdin, protocol_out)


if __name__ == "__main__":
    raise SystemExit(main())
