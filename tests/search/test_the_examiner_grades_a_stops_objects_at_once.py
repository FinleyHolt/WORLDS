"""The Examiner grades a stop's objects at once, and folds them in order.

Each observation at a stop has its own Examiner transcript, so the calls run
concurrently, up to ``runtime_examiner_max_concurrent`` (three in the
shipped config); every one reads the memory as the stop began. Their
verdicts fold into the memory and the Judge's archive in observation order,
whichever call finished first, so a pass grades the same whatever the serve's
timing. The next stop's Examiner reads each object's verdict from memory,
the one it grades first. With the knob at one, the calls run one at a time.

Driven through the loop's public seam against the loopback serve, which
holds every grading until the stop's calls are all out and answers the first
object's verdict last. Vacuity floor: three calls were in flight at once,
and the first finished last.
"""

from __future__ import annotations

import re
import threading

import pytest

from tests.wire import examined, grade_stop, map_object, reasoner_record
from worlds.search import SearchLoopConfig
from worlds.search.feature_tour import TourViewpoint

FIDS = ("buildings_1", "buildings_2", "buildings_3")


def _asked(fid: str) -> dict:
    return {"target_fid": fid, "question_ids": [f"r0::q{fid[-1]}"]}


def _loop(engine, concurrent: int):
    leaves = [{"id": f"r0::q{fid[-1]}", "kind": "leaf", "text": f"is {fid} red?", "referent_fid": fid}
              for fid in FIDS]
    loop = engine([map_object(fid, (10, 10 + 10 * i)) for i, fid in enumerate(FIDS)],
                  reasoners=[reasoner_record(0, target_noun="building", questions=leaves,
                                             observations=[_asked(fid) for fid in FIDS])],
                  cfg=SearchLoopConfig(runtime_examiner_max_concurrent=concurrent))
    engine.serve.commit_fid = "buildings_1"
    return loop


@pytest.fixture
def timed(engine):
    """The serve holds each grading until ``expect`` calls are out (or
    ``hold_s`` has passed), and (``first_last``) answers the first object's
    verdict only after the others'. Returns its state, ``most`` the most
    calls it saw in flight at once."""
    serve = engine.serve
    lock = threading.Lock()
    state = {"in_flight": 0, "most": 0, "expect": 3, "first_last": True, "hold_s": 10.0}
    all_out = threading.Event()
    others_done = {fid: threading.Event() for fid in FIDS[1:]}
    examine, verdict = serve.script["examine"], serve.script["verdict"]

    def hold(body: dict) -> dict:
        with lock:
            state["in_flight"] += 1
            state["most"] = max(state["most"], state["in_flight"])
            if state["in_flight"] >= state["expect"]:
                all_out.set()
        all_out.wait(state["hold_s"])
        try:
            return examine(body)
        finally:
            with lock:
                state["in_flight"] -= 1

    def answer_first_last(body: dict) -> dict:
        (fid,) = set(re.findall(r"CANDIDATE: (buildings_\d)", str(body["messages"])))
        if fid == FIDS[0] and state["first_last"]:
            for done in others_done.values():
                done.wait(5.0)
        reply = verdict(body)
        if fid in others_done:
            others_done[fid].set()
        return reply

    serve.script["examine"], serve.script["verdict"] = hold, answer_first_last
    return state


def test_a_stops_objects_are_graded_at_once_and_folded_in_order(engine, timed):
    loop = _loop(engine, concurrent=3)
    serve = engine.serve
    prep, _ = grade_stop(loop, TourViewpoint(fid="stop_000", xy=(41.0, 41.0),
                                             observations=tuple(_asked(fid) for fid in FIDS)), workdir=engine.workdir, step_idx=0)

    assert timed["most"] == 3
    assert [entry["verdict"]["candidate_fid"] for entry in prep.observations_with_verdicts] == list(FIDS)
    assert all("(no prior stops on this tour)" in examined(b)[0] for b in serve.bodies("examine"))

    # The next stop's Examiner reads every verdict, the one it grades first.
    timed["expect"] = 1
    grade_stop(loop, TourViewpoint(fid="stop_001", xy=(41.0, 61.0), observations=(_asked("buildings_3"),)),
               workdir=engine.workdir, step_idx=1)
    memory = examined(serve.bodies("examine")[-1])[0].split("MEMORY", 1)[1].split("===", 1)[0]
    rows = [line.strip() for line in memory.splitlines() if line.strip().startswith("- buildings_")]
    assert rows[0].startswith("- buildings_3 (current): passed=")
    assert {row.split(":", 1)[0].split()[1] for row in rows} == set(FIDS)

    loop.judge_tour_end(workdir=engine.workdir, operator_intel="the red building")
    judged = serve.user_texts("judge")[-1]
    order = re.findall(r"candidate (buildings_\d) @ (stop_\d+)", judged)
    assert order == [(fid, "stop_000") for fid in FIDS] + [("buildings_3", "stop_001")]


def test_at_one_the_calls_run_one_at_a_time(engine, timed):
    loop = _loop(engine, concurrent=1)
    # Never two out: each grading waits out a short hold, alone.
    timed["expect"], timed["first_last"], timed["hold_s"] = 2, False, 0.3
    grade_stop(loop, TourViewpoint(fid="stop_000", xy=(41.0, 41.0),
                                   observations=tuple(_asked(fid) for fid in FIDS[:2])), workdir=engine.workdir, step_idx=0)
    assert timed["most"] == 1
