"""At the stop-round deadline the round's calls are cancelled and its late writes land nowhere.

A thread still running when the round closes keeps the search loop's state in
reach: an Examiner call folds verdicts into the archive the Judge reads, and a
Reasoner round records a stop in its history and turns in its transcript.
Closing the round sets the cancel event every one of its calls watches, so a
call out on the wire is aborted, and each write the round's threads make
finds the round closed and is dropped: the Judge reads no verdict and no
ranking from the round (the Reasoner by its pre-flight ranking), and the
Reasoner's history and transcript read as if the round never ran. Here the
serve holds the Examiner's call and the Reasoner's round until the test is
over, so only the deadline (two seconds, ample for both to be sent) ends
them. A prep or a round handed its work just before the close and started
just after finds its round closed too. Vacuity floor: both calls were out on
the wire when the round closed, and a stop graded afterwards reaches the
serve.
"""

from __future__ import annotations

import threading

import pytest

from tests.wire import grade_stop, map_object, reasoner_record
from worlds.search.feature_tour import TourViewpoint

LEAF = {"id": "r0::q1", "kind": "leaf", "text": "is the roof red?",
        "referent_fid": "buildings_1", "attribute_axis": "other"}
ASKED = {"target_fid": "buildings_1", "question_ids": ["r0::q1"]}


@pytest.fixture
def armed(engine):
    """A loop with one Reasoner armed on the red-roof question, its pre-flight
    binding the building, against a serve that answers every role at once."""
    loop = engine([map_object("buildings_1", (10, 20))],
                  reasoners=[reasoner_record(
                      0, target_noun="building", observations=[ASKED], questions=[LEAF],
                      bindings=[{"name": "building", "status": "resolved",
                                 "candidates": [{"feature_id": "buildings_1", "reason": "red"}]}])],
                  instruction="the red roof")
    engine.serve.question, engine.serve.commit_fid = "is the roof red?", "buildings_1"
    return loop


def _held(answer, arrived: threading.Event, release: threading.Event):
    """``answer``, given only once ``release`` is set; ``arrived`` is set
    when the request arrives."""

    def hold(body: dict) -> dict:
        arrived.set()
        release.wait(30.0)
        return answer(body)

    return hold


def test_the_deadline_cancels_the_rounds_calls_and_drops_their_writes(armed, engine, sweep, monkeypatch):
    serve = engine.serve
    arrived = {role: threading.Event() for role in ("examine", "stop_round")}
    release = threading.Event()
    answers = {role: serve.script[role] for role in arrived}
    for role in arrived:
        serve.script[role] = _held(answers[role], arrived[role], release)
    monkeypatch.setenv("SEARCH_COMPILE_WORKDIR", str(engine.workdir))
    try:
        # The first stop asks nothing, so its prep lands and the Reasoner's
        # round on it starts; the second stop's prep calls the Examiner.
        late = sweep(armed, [
            TourViewpoint(fid="stop_000", xy=(10.0, 20.0), altitude_m=90.0, heading_deg=0.0),
            TourViewpoint(fid="stop_001", xy=(41.0, 21.0), altitude_m=90.0, heading_deg=0.0,
                          observations=(ASKED,)),
        ], description="the red roof", stop_round_deadline_s=2.0, grid_shape=(100, 100))
    finally:
        release.set()
    # Answered at last, the stragglers finish: whatever they would write lands now.
    for t in threading.enumerate():
        if t.name.startswith("quick-par-bc"):
            t.join(30.0)
    serve.script.update(answers)

    assert late == 2 and all(event.is_set() for event in arrived.values())
    # The Judge found nothing the round wrote: no verdict, and the Reasoner
    # read by its pre-flight ranking, having recorded none.
    (judged,) = serve.user_texts("judge")
    assert "(no runtime examiner verdicts archived this tour)" in judged
    assert "  r0: [preflight resolution]" in judged
    # The Reasoner's next round finds stop_000 unseen and no turn of the
    # cancelled round in its transcript.
    (cancelled,) = serve.user_texts("stop_round")
    grade_stop(armed, TourViewpoint(fid="stop_000", xy=(10.0, 20.0)), workdir=engine.workdir, step_idx=9)
    assert serve.roles().count("stop_round") == 2, "the cancelled round's stop stayed in the history"
    retried = serve.bodies("stop_round")[-1]["messages"]
    assert "stop_000" in serve.user_texts("stop_round")[-1]
    assert cancelled not in [m.get("content") for m in retried[:-1]]


def test_work_started_after_its_round_closed_writes_nothing(armed, engine):
    """The event travels with the work, so a thread that picked a stop up
    before the close and calls in after it is still the closed round's."""
    serve = engine.serve
    closed = threading.Event()
    closed.set()
    prep = armed.advance_at_stop_prep(
        stop_id="stop_001", pose_xy=(41.0, 21.0), alt_m=90.0, heading_deg=0.0,
        observations=[ASKED], step_idx=1, frame_idx=1, cancel_event=closed,
    )
    assert prep.observations_with_verdicts == [{"observation": ASKED, "verdict": {}}]
    assert armed.advance_at_stop_reasoner_for_rid(rid=0, prep_record=prep, cancel_event=closed) == (None, None)
    assert serve.roles() == []
    # Nothing was recorded: the same stop graded in an open round is the
    # Reasoner's first sight of it, and the Judge reads that round's verdict alone.
    grade_stop(armed, TourViewpoint(fid="stop_001", xy=(41.0, 21.0), observations=(ASKED,)), workdir=engine.workdir, step_idx=1)
    assert serve.roles().count("stop_round") == 1
    armed.judge_tour_end(workdir=engine.workdir, operator_intel="the red roof")
    (judged,) = serve.user_texts("judge")
    assert judged.count("candidate buildings_1 @ stop_001") == 1
