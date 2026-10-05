"""One stop at a time, the harness drives the engine in the bench's order.

A stub engine records what is called; the harness must fold perception
before it examines, examine before the Judge, call the Judge only when the
tour is exhausted, hand the Judge's second pass back as stops, and turn a
commit into the graph object's xy. A revision replaces the tour from the
new turn's ``tour.json``. The stub engine writes its commit through the
search loop's own writer, so the commit the harness reports is read off
``flight/commit_decision.json``, and ``end`` stamps how the mission ended
and how many stops it observed on that same decision. Vacuity floor: the
engine sees at least six calls per flown stop and the row that lands names
the commit.
"""

from __future__ import annotations

import json
import threading
from types import SimpleNamespace

import numpy as np

import benchmarks.flight.harness as H
from benchmarks.flight.harness import FlightHarness, _Mission
from worlds.search import SearchLoop
from worlds.search.commit_decision import commit_decision_path
from worlds.bench.episode import EpisodeState
from worlds.bench.feature_tour import FeatureTour, TourViewpoint
from worlds.perception.geolocate import TileFrame


class StubEngine:
    def __init__(self, workdir, decisions):
        self.calls: list[str] = []
        self.workdir = workdir
        self.decisions = list(decisions)
        self.state = SimpleNamespace(compile_seq=1, reasoner_alive_rids={0, 1}, judge_extension_count=0)
        self._lock = threading.Lock()
        self._cfg = SimpleNamespace(judge_max_extensions=2)
        self.locked = None
        self.xy = None

    def update_perception(self, **kw):
        self.calls.append(f"update_perception@{kw['step_idx']}")
        return []

    def advance_at_stop_prep(self, **kw):
        self.calls.append(f"prep:{kw['stop_id']}:frame{kw['frame_idx']}")
        return SimpleNamespace(observations_with_verdicts=[{"record": {
            "candidate_fid": "parking_3", "predicates_passed": ["rows"], "predicates_failed": [],
            "predicates_unknown": [], "confidence": 0.9}}])

    def advance_at_stop_reasoner_for_rid(self, *, rid, prep_record):
        self.calls.append(f"rid{rid}")
        return None, None

    def advance_at_stop_finalize(self, **kw):
        self.calls.append("finalize")

    def judge_tour_end(self, **kw):
        self.calls.append("judge")
        d = self.decisions.pop(0)
        if d.get("terminal") == "submit_final_target":
            self.locked, self.xy = d["target_fid"], (31.0, 41.0)
            d["world_xy_resolved"] = list(self.xy)
        blocks = SimpleNamespace(operator_intel="go", parser_decomposition={}, neighbours_block="",
                                 alive_reasoner_candidates={}, runtime_examiner_verdicts=[])
        SearchLoop._write_judge_decision(workdir=self.workdir, decision=d, extension_idx=len(self.calls), blocks=blocks)
        return d

    def snapshot(self):
        return SimpleNamespace(locked_detection_id=self.locked, confirmed_target_xy=self.xy,
                               lock_step=0, terminate_step=None, compile_seq=self.state.compile_seq)

    def should_compile(self, text):
        return text != "go"

    def begin_turn(self, **kw):
        self.calls.append("begin_turn")

    def update_compile_delta(self, **kw):
        self.calls.append(f"delta:{kw['instruction']}@{kw['pose_xy']}")
        turn = self.workdir / "compile" / f"turn_{kw['step_idx']:04d}"
        turn.mkdir(parents=True)
        (turn / "tour.json").write_text(json.dumps({"stops": [
            {"stop_id": "stop_new", "pose": {"x": 70.0, "y": 80.0, "alt_m": 88.0, "heading_deg": 10.0},
             "observations": [{"target_fid": "parking_3"}]}]}))
        self.state.compile_seq += 1

    def shutdown(self):
        self.calls.append("shutdown")


def _harness(tmp_path, monkeypatch, decisions):
    engine = StubEngine(tmp_path, decisions)
    graph = SimpleNamespace(nodes={"parking_3": SimpleNamespace(name="the lot", class_name="parking", provenance="prebaked")})
    h = FlightHarness.__new__(FlightHarness)
    h.cfg = SimpleNamespace(fov_m=0.0, render_yaw="heading", rgb_upscale_px=8, altitude_cap_m=90.0, success_radius_m=20.0)
    h.out_root = tmp_path
    h.on_transcript = None
    state = EpisodeState(pose_xy=(0.0, 0.0), altitude_m=86.0, graph=graph)
    h.mission = _Mission(
        mission_id="m::1#0", map_name="stanford_block_0", instruction="go", workdir=tmp_path,
        target_xy=(31.0, 41.0), assets=SimpleNamespace(bounds=SimpleNamespace(x_min=0.0, y_min=0.0, x_max=100.0, y_max=100.0),
                                                       cell_size_m=2.0, grid_shape=(50, 50), raster=None),
        graph=graph, state=state, perception=SimpleNamespace(detect=lambda obs, xy, instruction_hint=None: []),
        search_loop=engine, tile_frame=TileFrame(0.0, 0.0, 2.0, (50, 50)), sensor=None, ground_z=16.74, cruise_z=86.0,
        feature_tour=FeatureTour([TourViewpoint("stop_000", (10.0, 20.0), 0.5), TourViewpoint("stop_001", (30.0, 40.0), 0.5, 86.0, 45.0)]),
    )
    fake_obs = SimpleNamespace(rgb=np.zeros((4, 4, 3), np.uint8), ortho_view_corners_xy=((0, 1), (1, 1), (1, 0), (0, 0)), tile=None)
    monkeypatch.setattr(H, "crop_observation", lambda *a, **k: fake_obs)
    monkeypatch.setattr(H, "project_and_stamp_ortho_detections", lambda *a, **k: {})
    monkeypatch.setattr(H, "_stop_observations_from_tour", lambda *, cursor: [{"cursor": cursor}])

    def extend(*, search_loop, feature_tour, viewpoints, bounds_tuple, cell_size_m):
        for vp in viewpoints:
            feature_tour.viewpoints.append(TourViewpoint(vp["target_fid"], (50.0, 50.0), 0.0))
        return (50.0, 50.0)

    monkeypatch.setattr(H, "_apply_judge_extension", extend)
    monkeypatch.setattr(H.record, "write_attempt", lambda rec, **kw: {**rec, "commit_fid": "parking_3", "commit_path": "judge"})
    monkeypatch.setattr(H, "episode_usage", lambda **kw: {})
    return h, engine


def test_stops_then_second_pass_then_commit(tmp_path, monkeypatch):
    h, engine = _harness(tmp_path, monkeypatch, [
        {"terminal": "request_second_pass", "viewpoints_to_revisit": [{"target_fid": "parking_3"}], "reason": "rows unseen"},
        {"terminal": "submit_final_target", "target_fid": "parking_3"},
    ])
    # A low vehicle does not lower the tour: the next stop flies at cruise.
    d1 = h.at_stop("stop_000", {"x": 10, "y": 20, "z": 20, "heading_deg": 0})
    assert d1.kind == "next" and [s.stop_id for s in d1.tour.stops] == ["stop_001"]
    assert d1.tour.stops[0].z == 86.0
    assert engine.calls == ["update_perception@0", "prep:stop_000:frame0", "rid0", "rid1", "finalize"]
    d2 = h.at_stop("stop_001", {"x": 30, "y": 40, "z": 86, "heading_deg": 45})
    assert d2.kind == "tour" and [s.stop_id for s in d2.tour.stops] == ["parking_3"]
    assert engine.calls[-1] == "judge" and engine.calls.count("judge") == 1
    d3 = h.at_stop("parking_3", {"x": 50, "y": 50, "z": 86, "heading_deg": 0})
    assert d3.kind == "commit" and d3.fid == "parking_3" and d3.name == "the lot" and d3.xy == (31.0, 41.0)
    assert d3.commit_path == "judge"
    row = h.end("commit", {"x": 31, "y": 41})
    # Three stops; the launch visit is start()'s, not built here, and the end
    # pose is final_pos_xy and no visit (under the interleaved runner the
    # aircraft at one mission's end is on another's leg).
    assert row["commit_fid"] == "parking_3" and row["metrics"]["SR"] == 1.0 and row["metrics"]["steps_taken"] == 3
    assert row["visited_xy"][-1] == [50.0, 50.0] and row["final_pos_xy"] == [31.0, 41.0]
    assert engine.calls[-1] == "shutdown" and len(engine.calls) >= 18
    said = [json.loads(line)["kind"] for line in (tmp_path / "conversation.jsonl").read_text().splitlines()]
    assert said == ["stop", "stop", "judge", "stop", "commit", "ended"]


def test_a_revision_replaces_the_tour_from_the_new_turn(tmp_path, monkeypatch):
    h, engine = _harness(tmp_path, monkeypatch, [{"terminal": "submit_final_target", "target_fid": "parking_3"}])
    assert h.tasking("go", {"x": 5, "y": 5}) is None
    tour = h.tasking("revised", {"x": 5.0, "y": 6.0, "z": 86, "heading_deg": 12})
    assert engine.calls == ["begin_turn", "delta:revised@(5.0, 6.0)"]
    assert [s.stop_id for s in tour.stops] == ["stop_new"] and tour.stops[0].z == 88.0
    assert h.mission.instruction == "revised" and h.mission.feature_tour.cursor == 0
    seen: list[int] = []
    monkeypatch.setattr(H, "_stop_observations_from_tour", lambda *, cursor: seen.append(cursor) or [])
    d = h.at_stop("stop_new", {"x": 70, "y": 80, "z": 88, "heading_deg": 10})
    # The new tour's first stop reads stop 0 of the NEW tour.json, and the
    # frame counter keeps counting across the recompile.
    assert seen == [0] and d.kind == "commit" and "prep:stop_new:frame0" in engine.calls


def test_end_stamps_how_the_mission_ended_on_the_decision(tmp_path, monkeypatch):
    h, engine = _harness(tmp_path, monkeypatch, [{"terminal": "submit_final_target", "target_fid": "parking_3"}])
    h.at_stop("stop_000", {"x": 10, "y": 20, "z": 86, "heading_deg": 0})
    d = h.at_stop("stop_001", {"x": 30, "y": 40, "z": 86, "heading_deg": 45})
    assert d.kind == "commit" and d.commit_path == "judge"
    h.end("commit", {"x": 31, "y": 41})
    dec = json.loads(commit_decision_path(tmp_path).read_text())["decision"]
    assert dec["ended_by"] == "commit" and dec["flights_flown"] == 2
    # Every key the writer stamped is still there.
    assert dec["target_fid"] == "parking_3" and dec["commit_path"] == "judge"
    assert dec["world_xy_resolved"] == [31.0, 41.0]


def test_an_aborted_mission_with_no_commit_writes_no_decision(tmp_path, monkeypatch):
    h, engine = _harness(tmp_path, monkeypatch, [])
    row = h.end("abort")
    assert row["commit_fid"] == "parking_3"  # the stubbed write_attempt's, not a decision's
    assert not commit_decision_path(tmp_path).exists() and "judge" not in engine.calls
