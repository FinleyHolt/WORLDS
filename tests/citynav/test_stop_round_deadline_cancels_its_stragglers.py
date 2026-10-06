"""At the stop-round deadline the round's calls are cancelled and its late writes land nowhere.

A thread still running when the round closes keeps the search loop's state in
reach: an Examiner call folds verdicts into the archive the Judge reads, and a
Reasoner round records a stop in its history and turns in its transcript.
Closing the round sets the cancel event every one of its calls watches, so a
call out on the wire is aborted, and each write the round's threads make
finds the round closed and is dropped: the archive holds no verdict, and the
Reasoner's history and transcript read as if the round never ran. Here an Examiner call and a Reasoner round both block
on their cancel event, so the test fails slowly if the deadline never sets it.
A prep or a round handed its work just before the close and started just after
finds its round closed too. Vacuity floor: both stragglers were in flight and
saw their events set.
"""

from __future__ import annotations

import threading
import types

import worlds.search.reasoning.examiner_agent as examiner_mod
import worlds.search.reasoning.reasoner_loop as reasoner_loop_mod
from worlds.search.feature_tour import TourViewpoint
from worlds.llm.http import CallCancelled
from worlds.search import SearchLoop, SearchLoopConfig
from worlds.search.reasoning.examiner_agent import ExaminerVerdict
from worlds.search.reasoning.reasoner_agent import Reasoner
from worlds.sws import GridDomain, WorldState
from worlds.sws.graph.model import MapObject, ObjectGraph

LEAF = {"id": "r0::q1", "kind": "leaf", "text": "is the roof red?"}
ASKED = {"target_fid": "buildings_1", "question_ids": ["r0::q1"]}


def _loop() -> SearchLoop:
    node = MapObject(id="buildings_1", class_name="buildings", name=None, tags={},
                     centroid=(10, 20), bbox=(9, 19, 11, 21), cell_count=9,
                     orientation=None, provenance="prebaked")
    graph = ObjectGraph(nodes={"buildings_1": node}, edges={}, cell_size_m=2.0)
    world = WorldState(grid_domain=GridDomain(height=50, width=50, cell_size_m=2.0),
                       scene=[], object_graph=graph)
    loop = SearchLoop(
        SearchLoopConfig(runtime_examiner_max_concurrent=1), world, tile_origin_xy=(0.0, 0.0),
        tile_name="t", base_features={},
        compiler=types.SimpleNamespace(vllm_url="", api_key="", model="m"),
    )
    loop.start(prebake_graph=graph, runtime_graph=graph)
    loop.state.reasoners = {0: Reasoner(vllm_url="", model="m")}
    loop.state.reasoner_alive_rids = {0}
    loop.state.reasoner_questions = {0: [LEAF]}
    return loop


def test_the_deadline_cancels_the_rounds_calls_and_drops_their_writes(monkeypatch, sweep):
    seen: dict[str, threading.Event] = {}

    def _examine(*, bundle, cancel_event, **_kw):
        seen["examiner"] = cancel_event
        cancel_event.wait(5.0)
        return ExaminerVerdict(candidate_fid=bundle.candidate_fid,
                               predicates_passed=["is the roof red?"], confidence=0.9)

    def _round(*, reasoner, user_message, **_kw):
        reasoner.append_user(user_message)
        seen["reasoner"] = reasoner.cancel_event
        reasoner.cancel_event.wait(5.0)
        raise CallCancelled("cancelled in flight")

    monkeypatch.setattr(examiner_mod, "score_one_candidate_vlm", _examine)
    monkeypatch.setattr(reasoner_loop_mod, "advance_reasoner_one_round", _round)
    monkeypatch.setattr(SearchLoop, "judge_tour_end", lambda self, **kw: None)
    monkeypatch.delenv("SEARCH_COMPILE_WORKDIR", raising=False)

    loop = _loop()
    reasoner = loop.state.reasoners[0]
    turns_before = list(reasoner.messages)
    # The first stop asks nothing, so its prep lands and the Reasoner's round
    # on it starts; the second stop's prep calls the Examiner.
    _phase_s, late = sweep(loop, [
        TourViewpoint(fid="stop_000", xy=(10.0, 20.0), prob=0.5, altitude_m=90.0, heading_deg=0.0),
        TourViewpoint(fid="stop_001", xy=(40.0, 50.0), prob=0.5, altitude_m=90.0, heading_deg=0.0,
                      observations=(ASKED,)),
    ], description="the red roof", stop_round_deadline_s=0.3, grid_shape=(50, 50))

    assert late == 2
    assert seen["examiner"].wait(1.0) and seen["reasoner"].wait(1.0)
    # The stragglers finish once cancelled; give them the moment to try to write.
    for t in threading.enumerate():
        if t.name.startswith("quick-par-bc"):
            t.join(5.0)
    assert loop.state._examiner_verdict_archive == []
    assert loop.state.reasoner_stop_history[0] == []
    assert reasoner.messages == turns_before


def test_work_started_after_its_round_closed_writes_nothing(monkeypatch):
    """The event travels with the work, so a thread that picked a stop up
    before the close and calls in after it is still the closed round's."""
    calls: list[str] = []
    monkeypatch.setattr(examiner_mod, "score_one_candidate_vlm",
                        lambda **kw: calls.append("examiner") or ExaminerVerdict(candidate_fid="x"))
    monkeypatch.setattr(reasoner_loop_mod, "advance_reasoner_one_round",
                        lambda **kw: calls.append("round"))
    loop = _loop()
    closed = threading.Event()
    closed.set()
    prep = loop.advance_at_stop_prep(
        stop_id="stop_001", pose_xy=(40.0, 50.0), alt_m=90.0, heading_deg=0.0,
        observations=[ASKED], step_idx=1, frame_idx=1, cancel_event=closed,
    )
    assert loop.state._examiner_verdict_archive == [] and loop.state.cross_pollinate_records == []
    assert loop.advance_at_stop_reasoner_for_rid(rid=0, prep_record=prep, cancel_event=closed) == (None, None)
    assert "round" not in calls and loop.state.reasoner_stop_history.get(0, []) == []
