"""The flight harness on stdin/stdout: how another process flies it.

A station that owns a vehicle (the ground station on the paper's PX4
quadrotor, or PX4 in the loop) runs this as a child and speaks
newline-delimited JSON:

    in   {"cmd": "catalog"}
    in   {"cmd": "start", "instruction": ..., "map": ..., "start_xy": [x, y],
          "heading_deg": ..., "episode_id": ..., "target_xy": [x, y] | null}
    in   {"cmd": "tasking", "text": ..., "pose": {x, y, z, heading_deg}}
    in   {"cmd": "at_stop", "stop_id": ..., "pose": {...}, "frame": "<path.jpg>" | "frame_b64": "<base64>" | null (the ortho at the pose is observed, as the twin observes),
          "frame_corners_xy": [[x, y], [x, y], [x, y], [x, y]] | null}   the frame's ground footprint [FL, FR, BR, BL], when the caller posed it
    in   {"cmd": "end", "reason": ..., "pose": {...} | null}   "abort" skips the forced Judge; "commit", the default, lands as "no_commit" when no commit event went out
    in   {"cmd": "shutdown"}
    out  {"event": "ready", "pid", "config", "out_root", "split", "model"}   once, warm
    out  {"event": "catalog", "missions": [...]}
    out  {"event": "tour", "turn", "stops": [{stop_id, xy, z, heading_deg}], ...}   start, tasking, or the Judge's second pass
    out  {"event": "unchanged"}                       a tasking that repeats the instruction
    out  {"event": "next", "turn", "stops": [...]}    fly on
    out  {"event": "commit", "fid", "name", "xy", "commit_path"}   fly to xy and hold; then "end"
    out  {"event": "ended", "row": {...}}             the mission closed (after "end", or with no commit)
    out  {"event": "transcript", "kind", "said", ...}  as the harness says it
    out  {"event": "fatal", "cmd", "detail"}          the command failed; a failed start closes the mission it opened, and an end whose forced Judge failed closes it with no row; after any other the mission stays open at the pose the command reported: a failed tasking keeps the tour being flown, and a failed at_stop has consumed its stop, and one that failed before its round finalized left no Reasoner turn (its detections, Examiner verdicts and graph checks stand), so the next at_stop is the tour's next stop (past the last, a tasking or end follows); an at_stop whose forced Judge failed closed the mission with no row
    out  {"event": "error", "detail"}                 a line that is not a JSON object, an unknown cmd, or an at_stop whose stop_id, pose, frame or frame_corners_xy cannot be read; the mission is untouched (an at_stop's stop stands)
    out  {"event": "bye"}                             after shutdown

Poses and stops are tile-local metres, ``z`` in the DSM's datum; the
station converts lon/lat and height above launch at its side. A frame is a
JPEG or PNG path the harness reads. stdout carries ONLY the protocol: the
process's own stdout is redirected to stderr for the life of the server,
so a library that prints cannot corrupt the stream.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import logging
import math
import os
import sys

import numpy as np

from benchmarks.flight.harness import FlightHarness, unloadable_block_line
from benchmarks.citynav.paths import REPO_ROOT, load_env, require_checkout
from worlds.search.reasoning.errors import BlockAssetError

log = logging.getLogger(__name__)


def _num(v) -> float:
    """A JSON number that is finite, as a float."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"{v!r} is not a number")
    v = float(v)
    if not math.isfinite(v):
        raise ValueError(f"{v} is not a finite number")
    return v


def _pose(d: dict) -> dict[str, float | None]:
    def opt(key: str) -> float | None:
        return None if d.get(key) is None else _num(d[key])

    return {"x": _num(d["x"]), "y": _num(d["y"]), "z": opt("z"), "heading_deg": opt("heading_deg")}


def _corners(req: dict) -> list[tuple[float, float]] | None:
    """The frame's footprint: exactly four finite ``[x, y]`` corners, or None."""
    if req.get("frame_corners_xy") is None:
        return None
    corners = [(_num(x), _num(y)) for x, y in req["frame_corners_xy"]]
    if len(corners) != 4:
        raise ValueError(f"frame_corners_xy wants four [x, y] corners, got {len(corners)}")
    return corners


def _frame(req: dict) -> np.ndarray | None:
    """The stop's frame: a path the harness reads (``frame``), or the image
    inline (``frame_b64``) for a station with no shared disk."""
    from PIL import Image

    if req.get("frame_b64"):
        return np.asarray(Image.open(io.BytesIO(base64.b64decode(req["frame_b64"]))).convert("RGB"))
    if req.get("frame"):
        return np.asarray(Image.open(req["frame"]).convert("RGB"))
    return None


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
            cmd = req.get("cmd")
        except (ValueError, AttributeError):
            emit({"event": "error", "detail": "not a JSON object"})
            continue
        try:
            if cmd == "catalog":
                emit({"event": "catalog", "missions": harness.catalog})
            elif cmd == "start":
                tour = harness.start(
                    instruction=req["instruction"], map_name=req["map"],
                    start_xy=(float(req["start_xy"][0]), float(req["start_xy"][1])),
                    heading_deg=float(req.get("heading_deg") or 0.0),
                    episode_id=req.get("episode_id"),
                    target_xy=tuple(req["target_xy"]) if req.get("target_xy") else None,
                )
                m = harness.mission
                emit({"event": "tour", "mission_id": m.mission_id, "workdir": str(m.workdir), **tour.as_json()})
            elif cmd == "tasking":
                tour = harness.tasking(req["text"], _pose(req["pose"]) if req.get("pose") else None)
                emit({"event": "tour", **tour.as_json()} if tour is not None else {"event": "unchanged"})
            elif cmd == "at_stop":
                try:
                    stop_id, pose, frame = str(req["stop_id"]), _pose(req["pose"]), _frame(req)
                    corners = _corners(req)
                except Exception as exc:  # the request, not the mission, is at fault
                    emit({"event": "error", "detail": f"at_stop: {type(exc).__name__}: {exc}"})
                    continue
                emit(harness.at_stop(stop_id, pose, frame, frame_corners_xy=corners).as_json())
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
