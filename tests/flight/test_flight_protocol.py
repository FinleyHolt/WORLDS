"""The stdio protocol round-trips every command against a stub harness.

A station drives the harness through this stream and nothing else, so the
event for each command, its order, and the frame handoff are the contract.
Vacuity floor: at least eight events come back, and the frame the station
named reaches the harness as pixels.
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from benchmarks.flight.harness import Decision, Stop, Tour
from benchmarks.flight.stdio_server import serve


class StubHarness:
    def __init__(self, workdir: Path) -> None:
        self.config_path = Path("configs/stanford.yaml")
        self.out_root = workdir
        self.split = "stanford_paper"
        self.spec = SimpleNamespace(model_id="stub")
        self.catalog = [{"episode_id": "m::1#0", "instruction": "go", "map": "roble_block_0",
                         "start_xy": [0.0, 0.0], "target_xy": [1.0, 1.0]}]
        self.mission = None
        self.on_transcript = None
        self.calls: list = []
        self._workdir = workdir

    def start(self, **kw):
        self.calls.append(("start", kw))
        self.mission = SimpleNamespace(mission_id="m::1#0", workdir=self._workdir)
        self.on_transcript({"kind": "compile", "said": "turn 0"})
        return Tour(0, [Stop("stop_000", (10.0, 20.0), 86.0, 90.0)])

    def tasking(self, text, pose):
        self.calls.append(("tasking", text, pose))
        return None if text == "go" else Tour(1, [Stop("stop_001", (30.0, 40.0), 86.0, 0.0)])

    def at_stop(self, stop_id, pose, frame_rgb, frame_corners_xy=None):
        self.calls.append(("at_stop", stop_id, pose, None if frame_rgb is None else frame_rgb.shape, frame_corners_xy))
        return Decision("commit", fid="parking_3", name="lot", xy=(30.0, 40.0), commit_path="judge")

    def end(self, reason, pose):
        self.calls.append(("end", reason, pose))
        self.mission = None
        return {"episode_id": "m::1#0", "commit_fid": "parking_3"}


def test_every_command_answers_in_order(tmp_path):
    frame = tmp_path / "stop_0.png"
    Image.fromarray(np.zeros((6, 8, 3), np.uint8)).save(frame)
    lines = [
        {"cmd": "catalog"},
        {"cmd": "start", "instruction": "go", "map": "roble_block_0", "start_xy": [0, 0], "episode_id": "m::1#0"},
        {"cmd": "tasking", "text": "go", "pose": {"x": 1, "y": 2, "z": 86, "heading_deg": 5}},
        {"cmd": "tasking", "text": "revised", "pose": {"x": 1, "y": 2}},
        {"cmd": "at_stop", "stop_id": "stop_001", "pose": {"x": 30, "y": 40, "z": 86, "heading_deg": 0}, "frame": str(frame),
         "frame_corners_xy": [[0, 1], [1, 1], [1, 0], [0, 0]]},
        {"cmd": "end", "reason": "commit", "pose": {"x": 30, "y": 40}},
        {"cmd": "bogus"},
        {"cmd": "shutdown"},
    ]
    stub = StubHarness(tmp_path)
    out = io.StringIO()
    rc = serve(stub, io.StringIO("\n".join(json.dumps(x) for x in lines) + "\n"), out)
    assert rc == 0
    events = [json.loads(line) for line in out.getvalue().splitlines()]
    kinds = [e["event"] for e in events]
    assert len(events) >= 8
    assert kinds == ["ready", "catalog", "transcript", "tour", "unchanged", "tour", "commit", "ended", "error", "bye"]
    assert events[1]["missions"][0]["episode_id"] == "m::1#0"
    assert events[3]["workdir"] == str(tmp_path) and events[3]["stops"][0]["stop_id"] == "stop_000"
    assert events[5]["stops"][0]["xy"] == [30.0, 40.0]
    assert events[6]["fid"] == "parking_3" and events[6]["xy"] == [30.0, 40.0]
    assert events[7]["row"]["commit_fid"] == "parking_3"
    assert ("at_stop", "stop_001", {"x": 30.0, "y": 40.0, "z": 86, "heading_deg": 0}, (6, 8, 3),
            [(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)]) in stub.calls
    assert stub.calls[-1][0] == "end"


def test_a_json_line_that_is_not_an_object_is_an_error_and_the_mission_stays_open(tmp_path):
    lines = ['{"cmd": "start", "instruction": "go", "map": "roble_block_0", "start_xy": [0, 0]}',
             '"x"', '[1]', '7', 'null', '["at_stop"]', 'notjson', '{"cmd": "end", "reason": "commit"}',
             '{"cmd": "shutdown"}']
    stub = StubHarness(tmp_path)
    out = io.StringIO()
    assert serve(stub, io.StringIO("\n".join(lines) + "\n"), out) == 0
    kinds = [json.loads(line)["event"] for line in out.getvalue().splitlines()]
    assert kinds == ["ready", "transcript", "tour", *["error"] * 6, "ended", "bye"]
    assert [c[0] for c in stub.calls] == ["start", "end"]


def test_an_at_stop_whose_pose_or_frame_does_not_decode_is_an_error_and_the_stop_stands(tmp_path):
    good = {"x": 30, "y": 40, "z": 86, "heading_deg": 0}
    png = io.BytesIO()
    Image.fromarray(np.zeros((4, 4, 3), np.uint8)).save(png, format="PNG")
    b64 = base64.b64encode(png.getvalue()).decode()
    corners = [[0, 1], [1, 1], [1, 0], [0, 0]]
    bad = [
        {"stop_id": "stop_000", "pose": good, "frame_b64": b64, "frame": 5},
        {"stop_id": "stop_000", "pose": good, "frame_corners_xy": corners},
        {"stop_id": "stop_000", "pose": good, "frame_b64": b64, "frame_corners_xy": [[1, 1]] * 4},
        {"stop_id": "stop_000", "pose": good, "frame_b64": b64, "frame_corners_xy": [[0, 0], [1, 1], [2, 2], [3, 3]]},
        {"stop_id": "stop_000", "pose": good, "frame_b64": b64, "frame_corners_xy": [[1, 1], [0, 1], [0, 0], [1, 0]]},
        {"stop_id": "stop_000", "pose": good, "frame_b64": b64, "frame_corners_xy": [[0, 1], [1, 1], [0, 0], [2, 0]]},
        {"stop_id": "stop_000", "pose": good, "frame": str(tmp_path / "missing.jpg")},
        {"stop_id": "stop_000", "pose": good, "frame_b64": "not base64 of an image"},
        {"stop_id": "stop_000", "pose": {"x": "east", "y": 40}},
        {"stop_id": "stop_000", "pose": {**good, "z": "high"}},
        {"stop_id": "stop_000", "pose": [30, 40]},
        {"pose": good},
        {"stop_id": "stop_000", "pose": {**good, "heading_deg": float("nan")}},
        {"stop_id": "stop_000", "pose": good, "frame_corners_xy": [[0, 1], [1, 1], [1, 0]]},
        {"stop_id": "stop_000", "pose": good, "frame_corners_xy": [[0, 1], [1, 1], [1, "west"], [0, 0]]},
        {"stop_id": "stop_000", "pose": good, "frame_corners_xy": [[0, 1, 2], [1, 1], [1, 0], [0, 0]]},
        {"stop_id": "stop_000", "pose": good, "frame_corners_xy": ["01", "11", "10", "00"]},
        {"stop_id": "stop_000", "pose": {**good, "x": True}},
        {"stop_id": "stop_000", "pose": {**good, "y": "40"}},
        {"stop_id": None, "pose": good},
        {"stop_id": 5, "pose": good},
        {"stop_id": "", "pose": good},
        {"stop_id": "stop_000", "pose": good, "frame": ""},
        {"stop_id": "stop_000", "pose": good, "frame": False},
        {"stop_id": "stop_000", "pose": good, "frame_b64": ""},
        {"stop_id": "stop_000", "pose": {}},
    ]
    lines = [{"cmd": "start", "instruction": "go", "map": "roble_block_0", "start_xy": [0, 0]},
             *({"cmd": "at_stop", **b} for b in bad),
             {"cmd": "at_stop", "stop_id": "stop_000", "pose": good}, {"cmd": "shutdown"}]
    stub = StubHarness(tmp_path)
    out = io.StringIO()
    assert serve(stub, io.StringIO("\n".join(json.dumps(x) for x in lines) + "\n"), out) == 0
    events = [json.loads(line) for line in out.getvalue().splitlines()]
    assert [e["event"] for e in events] == ["ready", "transcript", "tour", *["error"] * len(bad), "commit", "bye"]
    assert all(e["detail"].startswith("at_stop:") for e in events if e["event"] == "error")
    assert [c[0] for c in stub.calls] == ["start", "at_stop"]


def test_a_command_whose_fields_do_not_decode_is_an_error_and_changes_nothing(tmp_path):
    """A start that does not decode opens no mission; a tasking or end that
    does not decode leaves the open mission untouched."""
    nan = float("nan")
    start = {"cmd": "start", "instruction": "go", "map": "roble_block_0", "start_xy": [0, 0]}
    bad_starts = [{**start, "start_xy": [nan, 0]}, {**start, "start_xy": [0, float("inf")]},
                  {**start, "heading_deg": nan}, {**start, "target_xy": [nan, 0]},
                  {**start, "target_xy": ["0", 0]}, {**start, "start_xy": [0]},
                  {**start, "target_xy": []}, {**start, "target_xy": 0},
                  {**start, "instruction": 5}, {**start, "instruction": None}, {**start, "instruction": ""},
                  {**start, "map": 7}, {**start, "map": None}, {**start, "map": " "},
                  {**start, "episode_id": [1, 2]}, {**start, "episode_id": 5}, {**start, "episode_id": ""}]
    tasking = {"cmd": "tasking", "text": "revised"}
    end = {"cmd": "end", "reason": "commit"}
    bad_mission = [{**tasking, "pose": {"x": nan, "y": 0}}, {**tasking, "pose": {"x": 0, "y": 0, "heading_deg": nan}},
                   {**tasking, "pose": {}}, {**tasking, "pose": []}, {**tasking, "pose": 0}, {**tasking, "pose": False},
                   {**tasking, "text": 5}, {**tasking, "text": None}, {**tasking, "text": ""},
                   {**end, "pose": {"x": nan, "y": 0}}, {**end, "pose": {"x": 0, "y": True}},
                   {**end, "pose": {}}, {**end, "pose": []}, {**end, "pose": 0}, {**end, "pose": False},
                   {**end, "reason": 5}, {**end, "reason": ""}]
    lines = [*bad_starts, start, *bad_mission, {"cmd": "end", "pose": {"x": 1, "y": 2}}, {"cmd": "shutdown"}]
    stub = StubHarness(tmp_path)
    out = io.StringIO()
    assert serve(stub, io.StringIO("\n".join(json.dumps(x) for x in lines) + "\n"), out) == 0
    events = [json.loads(line) for line in out.getvalue().splitlines()]
    assert [e["event"] for e in events] == ["ready", *["error"] * len(bad_starts), "transcript", "tour",
                                            *["error"] * len(bad_mission), "ended", "bye"]
    assert all(e["detail"].startswith(("start:", "tasking:", "end:")) for e in events if e["event"] == "error")
    assert stub.calls == [("start", {"instruction": "go", "map_name": "roble_block_0", "start_xy": (0.0, 0.0),
                                     "heading_deg": 0.0, "episode_id": None, "target_xy": None}),
                          ("end", "commit", {"x": 1.0, "y": 2.0, "z": None, "heading_deg": None})]


def test_the_field_config_allows_the_judge_the_controls_extensions():
    """The paper's method allows the Judge two extensions; the field config
    flies the method, so it allows the control's count."""
    from benchmarks.citynav.run.config import load_config

    assert load_config("configs/stanford.yaml").judge_max_extensions == \
        load_config("configs/citynav.yaml").judge_max_extensions == 2
