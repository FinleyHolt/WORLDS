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
    out  {"event": "fatal", "cmd", "detail"}          the harness failed the command; a failed start closes the mission it opened, and an end whose forced Judge failed closes it with no row; after any other the mission stays open at the pose the command reported: a failed tasking keeps the tour being flown, and a failed at_stop has consumed its stop, and one that failed before its round finalized left no Reasoner turn (its detections, Examiner verdicts and graph checks stand), so the next at_stop is the tour's next stop (past the last, a tasking or end follows); an at_stop whose forced Judge failed closed the mission with no row
    out  {"event": "error", "detail"}                 a line that is not a JSON object, an unknown cmd, or a command a field of which does not decode; nothing changes
    out  {"event": "bye"}                             after shutdown

Every command's fields are decoded before the harness runs it: a text
field is a non-empty JSON string, a number is a finite JSON number, a pair
``[x, y]`` holds two, a pose is an object with ``x`` and ``y`` (``z`` and
``heading_deg`` optional), a frame is a readable image given as one of
``frame`` or ``frame_b64``, and ``frame_corners_xy`` comes with a frame and
is a convex footprint ``[FL, FR, BR, BL]`` turning clockwise seen from
above. The optional
fields (``heading_deg``, ``episode_id``, ``target_xy``, a tasking's or
end's ``pose``, ``frame``/``frame_b64``, ``frame_corners_xy``, ``reason``)
are each absent only when missing or null. A command with a field that
does not decode is answered ``error`` and changes nothing: a start opens
no mission, and a tasking, at_stop or end leaves the open mission as it
was (an at_stop's stop stands).

Poses and stops are tile-local metres, ``z`` in the DSM's datum; the
station converts lon/lat and height above launch at its side. ``frame`` is
a JPEG or PNG path the harness reads; ``frame_b64`` is the same bytes
inline. stdout carries ONLY the protocol: the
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


def _str(v) -> str:
    """A JSON string with text in it."""
    if not isinstance(v, str) or not v.strip():
        raise ValueError(f"{v!r} is not a non-empty string")
    return v


def _xy(p) -> tuple[float, float]:
    x, y = p
    return _num(x), _num(y)


def _pose(d: dict) -> dict[str, float | None]:
    def opt(key: str) -> float | None:
        return None if d.get(key) is None else _num(d[key])

    return {"x": _num(d["x"]), "y": _num(d["y"]), "z": opt("z"), "heading_deg": opt("heading_deg")}


def _corners(req: dict) -> list[tuple[float, float]] | None:
    """The frame's footprint: four finite ``[x, y]`` corners ``[FL, FR, BR, BL]``
    that turn clockwise seen from above at every corner (a convex quad), or None."""
    if req.get("frame_corners_xy") is None:
        return None
    corners = [_xy(p) for p in req["frame_corners_xy"]]
    if len(corners) != 4:
        raise ValueError(f"frame_corners_xy wants four [x, y] corners, got {len(corners)}")
    turns = [(x1 - x0) * (y2 - y1) - (y1 - y0) * (x2 - x1)
             for (x0, y0), (x1, y1), (x2, y2) in zip(corners, corners[1:] + corners[:1], corners[2:] + corners[:2])]
    if not all(t < -1e-6 for t in turns):
        raise ValueError(f"frame_corners_xy {corners} are not a convex [FL, FR, BR, BL] footprint (clockwise from above)")
    return corners


def _frame(req: dict) -> np.ndarray | None:
    """The stop's frame: a path the harness reads (``frame``), or the image
    inline (``frame_b64``) for a station with no shared disk."""
    from PIL import Image

    if req.get("frame_b64") is not None and req.get("frame") is not None:
        raise ValueError("give frame or frame_b64, not both")
    if req.get("frame_b64") is not None:
        return np.asarray(Image.open(io.BytesIO(base64.b64decode(req["frame_b64"]))).convert("RGB"))
    if req.get("frame") is not None:
        return np.asarray(Image.open(req["frame"]).convert("RGB"))
    return None


def _decode(cmd, req: dict) -> dict:
    """The command's fields as the harness takes them; raises on any that does not decode."""
    def pose() -> dict | None:
        return None if req.get("pose") is None else _pose(req["pose"])

    if cmd == "start":
        return {"instruction": _str(req["instruction"]), "map_name": _str(req["map"]), "start_xy": _xy(req["start_xy"]),
                "heading_deg": 0.0 if req.get("heading_deg") is None else _num(req["heading_deg"]),
                "episode_id": None if req.get("episode_id") is None else _str(req["episode_id"]),
                "target_xy": None if req.get("target_xy") is None else _xy(req["target_xy"])}
    if cmd == "tasking":
        return {"text": _str(req["text"]), "pose": pose()}
    if cmd == "at_stop":
        kw = {"stop_id": _str(req["stop_id"]), "pose": _pose(req["pose"]), "frame_rgb": _frame(req),
              "frame_corners_xy": _corners(req)}
        if kw["frame_corners_xy"] is not None and kw["frame_rgb"] is None:
            raise ValueError("frame_corners_xy needs a frame")
        return kw
    if cmd == "end":
        return {"reason": "commit" if req.get("reason") is None else _str(req["reason"]), "pose": pose()}
    return {}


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
            kw = _decode(cmd, req)
        except Exception as exc:  # the request, not the mission, is at fault
            emit({"event": "error", "detail": f"{cmd}: {type(exc).__name__}: {exc}"})
            continue
        try:
            if cmd == "catalog":
                emit({"event": "catalog", "missions": harness.catalog})
            elif cmd == "start":
                tour = harness.start(**kw)
                m = harness.mission
                emit({"event": "tour", "mission_id": m.mission_id, "workdir": str(m.workdir), **tour.as_json()})
            elif cmd == "tasking":
                tour = harness.tasking(**kw)
                emit({"event": "tour", **tour.as_json()} if tour is not None else {"event": "unchanged"})
            elif cmd == "at_stop":
                emit(harness.at_stop(**kw).as_json())
            elif cmd == "end":
                emit({"event": "ended", "row": harness.end(**kw)})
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
