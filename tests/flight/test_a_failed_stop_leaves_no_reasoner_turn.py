"""A failed at_stop leaves no Reasoner turn, and a completed one is a visit.

A failed stop is consumed whole: every Reasoner round that finished before
the failure is taken back (its transcript turns and the stop in its
history), the rankings stay as they stood, and the stop's frame and masks
are released. A stop whose round completed is a visit even when saying so
fails. Vacuity floor: the first Reasoner's round really appended turns and
ranked a candidate before the failure, and the stop's frame was folded.
"""

from __future__ import annotations

import pytest

import benchmarks.flight.harness as H
import worlds.search.reasoning.stop_round as rounds
import worlds.search.stop_round as stop_rounds
from tests.flight.test_live_harness_order import _harness
from tests.search.test_sweep_checks_claims_on_a_built_graph import FEATURES, GRID, LEAVES
from tests.wire import reasoner_record
from worlds.search.reasoning.stop_round import CandidateBelief, RecordEvidenceReply

POSE = {"x": 10, "y": 20, "z": 86, "heading_deg": 0}


def _flown(tmp_path, monkeypatch, engine):
    h, _stub = _harness(tmp_path, monkeypatch, [])
    loop = engine(features=FEATURES, origin=(1000.0, 2000.0), grid_shape=GRID, reasoners=[
        reasoner_record(rid, target_noun="building", questions=LEAVES, observations=[
            {"target_fid": "buildings_0", "question_ids": ["r0::q1", "r0::q2"]}]) for rid in (0, 1)])
    h.mission.search_loop = loop
    monkeypatch.setattr(H, "write_detected_graph", lambda **kw: None)
    s = loop.state
    before = {rid: list(r.messages) for rid, r in s.reasoners.items()}
    return h, loop, s, before


def _ranks(fid):
    def round_(**kw):
        kw["reasoner"].append_user(kw["user_message"])
        kw["reasoner"].messages.append({"role": "assistant", "content": "ranked"})
        return RecordEvidenceReply(leader=CandidateBelief(fid, 0, "it"), alternatives=(), rationale="")
    return round_


def test_a_reasoner_that_raises_takes_back_the_rounds_that_finished(tmp_path, monkeypatch, engine):
    h, loop, s, before = _flown(tmp_path, monkeypatch, engine)
    ranks, folded = _ranks("buildings_9"), []

    def second_raises(**kw):
        if kw["rid_tag"] == "r1":
            folded.extend(s.perception_by_step)
            raise ValueError("a template that cannot render")
        reply = ranks(**kw)
        assert len(kw["reasoner"].messages) == len(before[0]) + 2
        return reply

    monkeypatch.setattr(rounds, "advance_reasoner_one_round", second_raises)
    with pytest.raises(ValueError):
        h.at_stop("stop_000", POSE)
    assert folded == [0]
    assert {rid: r.messages for rid, r in s.reasoners.items()} == before
    assert s.reasoner_stop_history == {0: [], 1: []}
    assert s.reasoner_candidates.get(0) is None and s.perception_by_step == {}
    assert h.mission.feature_tour.cursor == 1 and h.mission.state.visited_xy == [(0.0, 0.0)]


def test_a_stop_record_that_cannot_be_written_takes_back_the_ranking(tmp_path, monkeypatch, engine):
    h, loop, s, before = _flown(tmp_path, monkeypatch, engine)
    monkeypatch.setattr(rounds, "advance_reasoner_one_round", _ranks("buildings_9"))

    def unwritable(*a, **kw):
        assert s.reasoner_candidates[0][0].target_fid == "buildings_9"
        raise OSError("disk full")

    monkeypatch.setattr(stop_rounds, "_write_stop_round", unwritable)
    with pytest.raises(OSError):
        h.at_stop("stop_000", POSE)
    assert {rid: r.messages for rid, r in s.reasoners.items()} == before
    assert s.reasoner_candidates == {} and s.stop_round_seq == 0
    assert s.reasoner_stop_history == {0: [], 1: []} and s.perception_by_step == {}



def test_a_completed_stop_is_a_visit_when_saying_so_fails(tmp_path, monkeypatch):
    h, _engine = _harness(tmp_path, monkeypatch, [])

    def deaf(row):
        if row["kind"] == "stop":
            raise BrokenPipeError("station gone")

    h.on_transcript = deaf
    with pytest.raises(BrokenPipeError):
        h.at_stop("stop_000", POSE)
    assert h.mission.state.visited_xy == [(0.0, 0.0), (10.0, 20.0)]
