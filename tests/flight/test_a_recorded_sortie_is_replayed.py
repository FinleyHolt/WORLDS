"""A recorded sortie replays through the code in this tree.

The twin with ``--recording`` compiles each mission, and at each stop it
plans feeds the station's ``at_stop`` the frame the sortie took nearest that
stop, posed by the recording's own fix and attitude through the sortie's
``boresight.json`` (the GNSS bias on the fix, the corners under the mount);
a stop the sortie never
imaged within ``--max-offset`` ends the mission unimaged. The recording is a
``sensors.mcap`` written here in the recorder's shape (CDR JPEGs, JSON fixes
and attitude, the footer torn off as a power cut leaves it); the serve and
the segmenter are ``tests/wire.py``'s, the bake the tiny one with a georef
added. Vacuity floor: one frame reaches the segmenter from the recording and
the row lands with a commit; the far recording serves no frame.
"""

from __future__ import annotations

import io
import json
import shutil

import numpy as np
from PIL import Image
from pyproj import Transformer

from benchmarks.flight import recording, twin
from tests.citynav.conftest import BLOCK, INSTRUCTION, wire  # noqa: F401 (the fixture)
from worlds.perception.ortho.ground_level import GROUND_LEVEL

EPSG, ORIGIN = 32610, (500_000.0, 4_000_000.0)
STOP = (1265.0, 1220.0)  # the one stop the scripted serve's tour plans
BIAS = (1.0, -0.5)  # the synthetic solve's GNSS bias, east and north


def _cdr(jpeg: bytes) -> bytes:
    def string(b: bytes) -> bytes:
        out = len(b + b"\0").to_bytes(4, "little") + b + b"\0"
        return out + b"\0" * (-len(out) % 4)

    return b"\x00\x01\x00\x00" + bytes(8) + string(b"cam") + string(b"jpeg") + len(jpeg).to_bytes(4, "little") + jpeg


def _write_sortie(path, track: list[tuple[float, float]], frames: list[np.ndarray] | None = None,
                  msl: float = GROUND_LEVEL[BLOCK] + 40.0) -> None:
    """One fix, one heading and one frame per point of ``track`` (local
    metres), at ``msl``, a second apart, footer torn off. The frames are
    ``frames`` when given, else a gray one with a red square."""
    from mcap.writer import Writer

    to_wgs = Transformer.from_crs(f"EPSG:{EPSG}", "EPSG:4326", always_xy=True)
    if frames is None:
        rgb = np.full((48, 64, 3), 120, np.uint8)
        rgb[16:32, 24:40] = (220, 20, 20)
        frames = [rgb] * len(track)
    jpegs = []
    for rgb in frames:
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="JPEG", quality=95)
        jpegs.append(buf.getvalue())
    with path.open("wb") as fh:
        w = Writer(fh)
        w.start()
        image = w.register_schema(name="sensor_msgs/msg/CompressedImage", encoding="ros2msg", data=b"")
        js = w.register_schema(name="json", encoding="jsonschema", data=b"{}")
        cam = w.register_channel(topic=recording.CAMERA, message_encoding="cdr", schema_id=image)
        fix = w.register_channel(topic=recording.FIX, message_encoding="json", schema_id=js)
        att = w.register_channel(topic=recording.ATTITUDE, message_encoding="json", schema_id=js)
        for i, ((x, y), jpeg) in enumerate(zip(track, jpegs)):
            t = (1_789_000_000 + i) * 10**9
            lon, lat = to_wgs.transform(x + ORIGIN[0], y + ORIGIN[1])
            for ch, data in ((fix, {"lat": lat, "lon": lon, "altitudeMslMeters": msl}),
                             (att, {"heading_deg": 0.0, "roll_deg": 0.0, "pitch_deg": 0.0})):
                w.add_message(channel_id=ch, log_time=t, publish_time=t, data=json.dumps(data).encode())
            w.add_message(channel_id=cam, log_time=t + 1, publish_time=t + 1, sequence=i, data=_cdr(jpeg))
        w.finish()
    path.write_bytes(path.read_bytes()[:-64])


def _replay(tmp_path, monkeypatch, bake, track, *extra: str) -> dict:
    """The twin over ``track``'s sortie, on a copy of the tiny bake whose
    block carries a georef; the one row it lands, with its attempt dir."""
    tiles = tmp_path / "tiles"
    shutil.copytree(bake.tiles, tiles)
    meta = json.loads((tiles / f"{BLOCK}_meta.json").read_text())
    meta["georef"] = {"crs_utm_epsg": EPSG, "origin_e": ORIGIN[0], "origin_n": ORIGIN[1]}
    (tiles / f"{BLOCK}_meta.json").write_text(json.dumps(meta))
    monkeypatch.setenv("SEARCH_CITYNAV_TILES", str(tiles))
    missions = tmp_path / "flights.json"
    missions.write_text(json.dumps([{
        "area": "birmingham", "block": "13", "descriptions": [INSTRUCTION], "ann_ids": [1],
        "target_positions": [[1267.0, 1219.0, 12.0]], "trajectory": [[1210.0, 1205.0, 120.0]]}]))
    mcap = tmp_path / "sensors.mcap"
    _write_sortie(mcap, track)
    boresight = tmp_path / "boresight.json"
    boresight.write_text(json.dumps({"sensor": {"hfov_deg": 90.0, "vfov_deg": 73.7398, "mount_pitch_deg": 90.0},
                                     "nav_chain": {"gnss_bias_e_m": BIAS[0], "gnss_bias_n_m": BIAS[1]}}))
    monkeypatch.setattr(twin, "load_env", lambda: None)
    out = tmp_path / "out"
    assert twin.main(["--set", str(missions), "--recording", str(mcap), "--boresight", str(boresight),
                      "--ortho", str(bake.rgbd / f"{BLOCK}.png"), "--out-root", str(out), *extra]) == 0
    (row,) = [json.loads(line) for line in (out / "episodes.jsonl").read_text().splitlines()]
    return row | {"_attempt": out / row["workdir"]}


def test_the_frame_nearest_each_stop_is_served_at_its_own_pose(tmp_path, monkeypatch, wire, on_tiny_bake):  # noqa: F811
    track = [(1210.0 + 5 * i, 1205.0 + 1.5 * i) for i in range(20)]  # passes 1.5 m from the stop
    followups = tmp_path / "followups.json"
    followups.write_text(json.dumps({f"{BLOCK}::1#0": "Revised: the red car is now on the north side of Timet."}))
    row = _replay(tmp_path, monkeypatch, on_tiny_bake, track, "--followups", str(followups), "--tasking-at", "1")
    said = [json.loads(line) for line in (row["_attempt"] / "conversation.jsonl").read_text().splitlines()]
    assert [r["said"] for r in said if r["kind"] == "tasking"] == ["Revised: the red car is now on the north side of Timet."]
    (seen,) = [json.loads(line) for line in (row["_attempt"] / "frames.jsonl").read_text().splitlines()]
    assert seen["at"] == "stop_000" and seen["offset_m"] < 2.0 and seen["seq"] == 11
    # The tiny bake's ortho ends short of this footprint, so the frame stands on the chain.
    assert seen["registration"] == {"applied": False, "why": "the frame reaches off the map"}
    assert abs(seen["pose_xy"][0] - STOP[0] - BIAS[0]) < 0.01 and abs(seen["altitude_m"] - GROUND_LEVEL[BLOCK] - 40.0) < 0.01
    # The level 64 x 48 frame's footprint, 40 m up, centred on the biased camera.
    (x0, y1), (x1, _), (_, y0), _ = seen["corners_xy"]
    assert abs((x0 + x1) / 2 - STOP[0] - BIAS[0]) < 0.01 and abs(x1 - x0 - 80.0 * 63 / 64) < 0.01
    assert wire.sam.requests, "the recorded frame reached the segmenter"
    assert row["commit_fid"] == "buildings_1" and row["metrics"]["ended_by"] == "commit"


def test_a_stop_the_sortie_never_imaged_ends_the_mission_unimaged(tmp_path, monkeypatch, wire, on_tiny_bake):  # noqa: F811
    track = [(1210.0, 1205.0 + i) for i in range(5)]  # 55 m from the stop at best
    row = _replay(tmp_path, monkeypatch, on_tiny_bake, track)
    assert row["metrics"]["ended_by"] == "unimaged"
    assert not (row["_attempt"] / "frames.jsonl").exists() and not wire.sam.requests


def test_a_commit_the_forced_judge_makes_after_an_unimaged_stop_is_flown_to(tmp_path, monkeypatch, wire, on_tiny_bake):  # noqa: F811
    """The mission ends unimaged at the stop, the forced Judge commits, and the
    vehicle makes the final transit a stop-time commit gets: the row's final
    pose is the committed point, not the unimaged stop."""
    track = [(1210.0, 1205.0 + i) for i in range(5)]
    row = _replay(tmp_path, monkeypatch, on_tiny_bake, track)
    assert row["metrics"]["ended_by"] == "unimaged" and row["commit_fid"]
    committed = json.loads((row["_attempt"] / "flight" / "commit_decision.json").read_text())["candidate_world_xy"]
    assert row["final_pos_xy"] == list(committed[row["commit_fid"]]) != list(STOP)
