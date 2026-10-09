"""One stop at a time, the harness drives the engine in the bench's order.

A stub engine records what is called; the harness must fold perception
before it examines, examine before the Judge, call the Judge only when the
tour is exhausted, hand the Judge's second pass back as stops, and turn a
commit into the graph object's xy. A revision replaces the tour from the
new turn's ``tour.json``. The stub engine writes its commit through the
search loop's own writer, so the commit the harness reports is read off
``flight/commit_decision.json``. Vacuity floor: the
engine sees at least six calls per flown stop and the row that lands names
the commit.
"""

from __future__ import annotations

import contextlib
import json
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

import benchmarks.flight.harness as H
from benchmarks.citynav.run.adjudicate import COMMIT_PATH_JUDGE_LOST_TO_TRANSPORT
from benchmarks.flight.harness import FlightHarness, _Mission
from worlds.search.adjudication import write_judge_decision
from worlds.search.commit_decision import commit_decision_path
from benchmarks.citynav.run.episode import EpisodeState
from worlds.search.feature_tour import FeatureTour, TourViewpoint
from worlds.perception.geolocate import TileFrame
from worlds.perception.sam.detect_client import SamServerOutage


class StubEngine:
    def __init__(self, workdir, decisions):
        self.calls: list[str] = []
        self.observations: list[list[dict]] = []
        self.workdir = workdir
        self.decisions = list(decisions)
        self.state = SimpleNamespace(compile_seq=1, reasoner_alive_rids={0, 1}, judge_extension_count=0,
                                     last_intel_text="go", stop_rounds_lost_to_transport=0)
        self.judge_max_extensions = 2
        self.locked = None
        self.xy = None

    def alive_reasoner_ids(self):
        return sorted(self.state.reasoner_alive_rids)

    def spend_judge_extensions(self):
        self.state.judge_extension_count = max(self.state.judge_extension_count, self.judge_max_extensions)

    def update_perception(self, **kw):
        self.calls.append(f"update_perception@{kw['step_idx']}")
        return []

    def advance_at_stop_prep(self, **kw):
        self.calls.append(f"prep:{kw['stop_id']}:frame{kw['frame_idx']}")
        self.observations.append(kw["observations"])
        return SimpleNamespace(observations_with_verdicts=[
            {"observation": {"target_fid": "parking_3"}, "verdict": {
                "candidate_fid": "parking_3", "predicates_passed": ["rows"], "predicates_failed": [],
                "predicates_unknown": [], "confidence": 0.9, "n_crops": 2}},
            {"observation": {"target_fid": "parking_4"}, "verdict": {}}])

    def advance_at_stop_reasoner_for_rid(self, *, rid, prep_record):
        self.calls.append(f"rid{rid}")
        return None, None

    def advance_at_stop_finalize(self, **kw):
        self.calls.append("finalize")

    def stop_taken_back_on_failure(self, **kw):
        return contextlib.nullcontext()

    def judge_tour_end(self, **kw):
        self.calls.append("judge")
        d = self.decisions.pop(0)
        if d.get("terminal") == "submit_final_target":
            self.locked, self.xy = d["target_fid"], (31.0, 41.0)
            d["world_xy_resolved"] = list(self.xy)
        blocks = SimpleNamespace(operator_intel="go", reasoners_reading={}, neighbours_block="",
                                 alive_reasoner_candidates={}, runtime_examiner_verdicts=[])
        write_judge_decision(workdir=self.workdir, decision=d, extension_idx=len(self.calls), blocks=blocks,
                             candidate_world_xy={})
        return d

    def snapshot(self):
        return SimpleNamespace(locked_detection_id=self.locked, confirmed_target_xy=self.xy,
                               compile_seq=self.state.compile_seq)

    def should_compile(self, text):
        return text != "go"

    def update_compile(self, *, delta, **kw):
        assert delta
        self.calls.append(f"delta:{kw['instruction']}@{kw['pose_xy']}")
        turn = self.workdir / "compile" / f"turn_{kw['step_idx']:04d}"
        turn.mkdir(parents=True)
        (turn / "tour.json").write_text(json.dumps({"stops": [
            {"stop_id": "stop_new", "pose": {"x": 70.0, "y": 80.0, "alt_m": 88.0, "heading_deg": 10.0},
             "observations": [{"target_fid": "parking_3"}]}]}))
        self.state.compile_seq += 1
        self.state.last_intel_text = kw["instruction"]


def _harness(tmp_path, monkeypatch, decisions):
    engine = StubEngine(tmp_path, decisions)
    monkeypatch.setenv("SEARCH_COMPILE_WORKDIR", str(tmp_path))  # as start sets it
    graph = SimpleNamespace(nodes={"parking_3": SimpleNamespace(name="the lot", class_name="parking", provenance="prebaked")})
    h = FlightHarness.__new__(FlightHarness)
    h.cfg = SimpleNamespace(rgb_upscale_px=8, altitude_cap_m=90.0, success_radius_m=20.0)
    h.out_root = tmp_path
    h.on_transcript = None
    state = EpisodeState(pose_xy=(0.0, 0.0), altitude_m=86.0, graph=graph)
    state.record_visit()  # the launch pose, as start_engine records it
    h.mission = _Mission(
        mission_id="m::1#0", map_name="roble_block_0", instruction="go", workdir=tmp_path,
        target_xy=(31.0, 41.0), assets=SimpleNamespace(bounds=SimpleNamespace(x_min=0.0, y_min=0.0, x_max=100.0, y_max=100.0),
                                                       cell_size_m=2.0, grid_shape=(50, 50)),
        state=state, perception=SimpleNamespace(detect=lambda obs: [], sahi_tiles_failed=0),
        search_loop=engine, tile_frame=TileFrame(0.0, 0.0, 2.0, (50, 50)), ground_z=16.74, cruise_z=86.0,
        feature_tour=FeatureTour([TourViewpoint("stop_000", (10.0, 20.0)), TourViewpoint("stop_001", (30.0, 40.0), 86.0, 45.0)]),
    )
    fake_obs = SimpleNamespace(rgb=np.zeros((4, 4, 3), np.uint8), ortho_view_corners_xy=((0, 1), (1, 1), (1, 0), (0, 0)))
    monkeypatch.setattr(H, "crop_observation", lambda *a, **k: fake_obs)
    monkeypatch.setattr(H, "project_and_stamp_ortho_detections", lambda *a, **k: {})

    def extend(*, search_loop, feature_tour, viewpoints, bounds_tuple, cell_size_m):
        for vp in viewpoints:
            feature_tour.viewpoints.append(TourViewpoint(vp["target_fid"], (50.0, 50.0)))

    monkeypatch.setattr(H, "apply_judge_extension", extend)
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
    # Three stops after the launch pose; the end pose closes the track (the
    # commit leg) without counting as a stop.
    assert row["commit_fid"] == "parking_3" and row["metrics"]["SR"] == 1.0 and row["metrics"]["steps_taken"] == 3
    assert row["metrics"]["ended_by"] == "commit"
    assert row["visited_xy"][-2:] == [[50.0, 50.0], [31.0, 41.0]] and row["final_pos_xy"] == [31.0, 41.0]
    assert engine.calls[-1] == "judge" and len(engine.calls) == 17
    rows = [json.loads(line) for line in (tmp_path / "conversation.jsonl").read_text().splitlines()]
    assert [r["kind"] for r in rows] == ["stop", "stop", "judge", "stop", "commit", "ended"]
    # The graded observation is said; the one the Examiner skipped is not.
    assert rows[0]["said"].splitlines()[1:] == ["examiner parking_3 (2 crops, 0.90): PASS ['rows'] FAIL [] UNKNOWN []"]


def test_a_revision_replaces_the_tour_from_the_new_turn(tmp_path, monkeypatch):
    h, engine = _harness(tmp_path, monkeypatch, [{"terminal": "submit_final_target", "target_fid": "parking_3"}])
    assert h.tasking("go", {"x": 5, "y": 5}) is None
    tour = h.tasking("revised", {"x": 5.0, "y": 6.0, "z": 86, "heading_deg": 12})
    assert engine.calls == ["delta:revised@(5.0, 6.0)"]
    assert [s.stop_id for s in tour.stops] == ["stop_new"] and tour.stops[0].z == 88.0
    assert h.mission.instruction == "revised" and h.mission.feature_tour.cursor == 0
    d = h.at_stop("stop_new", {"x": 70, "y": 80, "z": 88, "heading_deg": 10})
    # The new tour's first stop carries the NEW tour.json's questions, and the
    # frame counter keeps counting across the recompile.
    assert engine.observations == [[{"target_fid": "parking_3"}]]
    assert d.kind == "commit" and "prep:stop_new:frame0" in engine.calls


def test_an_aborted_mission_with_no_commit_writes_no_decision(tmp_path, monkeypatch):
    h, engine = _harness(tmp_path, monkeypatch, [])
    row = h.end("abort")
    assert row["commit_fid"] == "parking_3"  # the stubbed write_attempt's, not a decision's
    assert not commit_decision_path(tmp_path).exists() and "judge" not in engine.calls


def test_an_end_with_no_commit_noted_is_stamped_no_commit(tmp_path, monkeypatch):
    # A station's bare end defaults its reason to "commit"; with no commit
    # before it, the forced Judge commits at the end pose and no leg flew.
    h, engine = _harness(tmp_path, monkeypatch, [{"terminal": "submit_final_target", "target_fid": "parking_3"}])
    row = h.end("commit", {"x": 10, "y": 20})
    assert engine.calls == ["judge"] and row["metrics"]["ended_by"] == "no_commit"


def test_the_commit_leg_is_scored_with_the_track(tmp_path, monkeypatch):
    # The only pose within the ring is the end pose: OSR reads it, and SPL
    # pays for the leg flown to it.
    h, _engine = _harness(tmp_path, monkeypatch, [{"terminal": "submit_final_target", "target_fid": "parking_3"}])
    h.at_stop("stop_000", {"x": 10, "y": 20, "z": 86, "heading_deg": 0})
    row = h.end("commit", {"x": 31, "y": 41})
    m = row["metrics"]
    assert row["visited_xy"] == [[0.0, 0.0], [10.0, 20.0], [31.0, 41.0]] and m["steps_taken"] == 1
    assert m["SR"] == 1 and m["OSR"] == 1
    flown = np.hypot(10, 20) + np.hypot(21, 21)
    assert m["spl_pos"] == round(np.hypot(31, 41) / flown, 4)


def test_a_fault_in_the_forced_judge_closes_the_mission_and_raises(tmp_path, monkeypatch):
    # As the bench's post-replay Judge: a defect is raised, with no row; a
    # transport loss lands the row and says so in its commit path.
    landed: list[dict] = []
    h, engine = _harness(tmp_path, monkeypatch, [])
    monkeypatch.setattr(H.record, "write_attempt", lambda rec, **kw: landed.append(rec) or rec)

    def defect(**kw):
        raise KeyError("a defect in the Judge")

    engine.judge_tour_end = defect
    with pytest.raises(KeyError):
        h.end("no_commit")
    assert h.mission is None and landed == []

    h, engine = _harness(tmp_path, monkeypatch, [])
    monkeypatch.setattr(H.record, "write_attempt", lambda rec, **kw: landed.append(rec) or rec)

    def lost(**kw):
        raise httpx.ConnectError("connection refused")

    engine.judge_tour_end = lost
    row = h.end("no_commit")
    assert h.mission is None and row["commit_path"] == COMMIT_PATH_JUDGE_LOST_TO_TRANSPORT


def test_a_stop_the_segmenter_failed_is_consumed_and_is_no_visit(tmp_path, monkeypatch):
    # A failed at_stop is final: the tour's next stop is the one after it,
    # and only a stop whose round completed is a visit.
    h, engine = _harness(tmp_path, monkeypatch, [{"terminal": "submit_final_target", "target_fid": "parking_3"}])
    monkeypatch.setattr(H, "SAM_RETRY_S", 0.0)

    def out(obs):
        raise SamServerOutage("down")

    detect, h.mission.perception.detect = h.mission.perception.detect, out
    with pytest.raises(SamServerOutage):
        h.at_stop("stop_000", {"x": 10, "y": 20, "z": 86, "heading_deg": 0})
    assert h.mission.feature_tour.cursor == 1 and [s.stop_id for s in h.remaining().stops] == ["stop_001"]
    assert h.mission.state.visited_xy == [(0.0, 0.0)] and engine.calls == []
    h.mission.perception.detect = detect
    assert h.at_stop("stop_001", {"x": 30, "y": 40, "z": 86, "heading_deg": 45}).kind == "commit"
    assert h.mission.state.visited_xy == [(0.0, 0.0), (30.0, 40.0)]
    assert engine.calls == ["update_perception@1", "prep:stop_001:frame1", "rid0", "rid1", "finalize", "judge"]


def test_a_stop_that_failed_after_its_fold_is_consumed(tmp_path, monkeypatch):
    # The frame was folded, so it is counted; the stop is no visit, and the
    # next stop folds and grades its own frame.
    h, engine = _harness(tmp_path, monkeypatch, [{"terminal": "submit_final_target", "target_fid": "parking_3"}])
    finalize = engine.advance_at_stop_finalize

    def fails_once(**kw):
        engine.advance_at_stop_finalize = finalize
        raise RuntimeError("stop record unwritable")

    engine.advance_at_stop_finalize = fails_once
    with pytest.raises(RuntimeError):
        h.at_stop("stop_000", {"x": 10, "y": 20, "z": 86, "heading_deg": 0})
    assert h.at_stop("stop_001", {"x": 30, "y": 40, "z": 86, "heading_deg": 45}).kind == "commit"
    assert engine.calls == ["update_perception@0", "prep:stop_000:frame0", "rid0", "rid1",
                            "update_perception@1", "prep:stop_001:frame1", "rid0", "rid1", "finalize", "judge"]
    m = h.end("commit", {"x": 31, "y": 41})["metrics"]
    assert (m["detected_nodes_by_stop"], m["sam_frames"], m["steps_taken"]) == ([0, 0], 2, 1)


def test_a_failed_last_stop_exhausts_the_tour(tmp_path, monkeypatch):
    # No Judge runs at a stop that failed; the station then revises or ends.
    h, engine = _harness(tmp_path, monkeypatch, [])
    h.mission.feature_tour.cursor = 1
    prep = engine.advance_at_stop_prep

    def fails(**kw):
        prep(**kw)
        raise RuntimeError("examiner 500")

    engine.advance_at_stop_prep = fails
    with pytest.raises(RuntimeError):
        h.at_stop("stop_001", {"x": 30, "y": 40, "z": 86, "heading_deg": 45})
    assert h.remaining().stops == [] and "judge" not in engine.calls
    # The stop past the last one still moves the vehicle to the pose it reported.
    with pytest.raises(RuntimeError, match="exhausted"):
        h.at_stop("stop_001", {"x": 60, "y": 70, "z": 86, "heading_deg": 45})
    row = h.end("abort")
    assert row["metrics"]["steps_taken"] == 0 and row["final_pos_xy"] == [60.0, 70.0]


def test_a_flown_row_carries_the_benchs_engine_costs(tmp_path, monkeypatch):
    # As a bench row: the detected nodes after each fold, the frames
    # segmented and their seconds, what the transport cost, and the
    # detected graph on disk, so the run's readers read a flight root as
    # they read a bench one.
    h, _engine = _harness(tmp_path, monkeypatch, [{"terminal": "submit_final_target", "target_fid": "parking_3"}])
    h.mission.reasoners_lost_to_transport = 1
    h.at_stop("stop_000", {"x": 10, "y": 20, "z": 86, "heading_deg": 0})
    m = h.end("commit", {"x": 31, "y": 41})["metrics"]
    assert (m["detected_nodes_by_stop"], m["sam_frames"], m["detected_nodes"]) == ([0], 1, 0)
    assert m["perception_s"] >= 0.0 and m["late_stop_results"] == 0
    assert (m["reasoners_lost_to_transport"], m["sam_tiles_failed"], m["stop_rounds_lost_to_transport"]) == (1, 0, 0)
    assert json.loads((tmp_path / "run" / "graph.json").read_text()) == {}
