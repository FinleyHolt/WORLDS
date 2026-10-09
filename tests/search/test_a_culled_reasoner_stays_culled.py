"""A Reasoner the race culled stays culled on disk, and the race is on disk.

The keep-first-M race keeps the first M valid plans and cancels the rest; a
straggler whose last call had already returned when the cull landed still
finishes its worker. The finalized records are written once, after the race,
so the straggler's late plan never overwrites its culled record. Beside them,
``race.json`` records each race of the turn: the Reasoners it cancelled,
the order they finished in, and why it ended.
"""

from __future__ import annotations

import json
import threading
import time

import pytest
from types import SimpleNamespace

from worlds.search.reasoning import compiler as C
from worlds.search.reasoning.workdir import CompileWorkdir

LEAF = {"id": "q1", "kind": "leaf", "text": "is it red?", "referent_fid": "parking_0"}


def _race(tmp_path, monkeypatch, *, slow: int):
    """Reasoners 1 and 2 race Ground and Ask for one kept plan (Reasoner 0
    has no Interpret plan, so race index and Reasoner id differ); ``slow``
    ends 0.3 s late. Returns the records, the workdir and an event set when the
    slow worker's Ground and Ask returns."""
    finished = threading.Event()

    def ground_and_ask(interpreted, *, ctx, reasoner_id, cancel_event, sam_concept_union, delta_intel,
                       examiner_enabled):
        if reasoner_id == slow:
            time.sleep(0.3)  # its last call returned; the cull lands before it ends
        try:
            return {"reasoner_id": reasoner_id, "error": None, "tour_plan_receipt": {"bindings": []},
                    "tour_plan_observations": [{"target_fid": "parking_0", "question_ids": ["q1"]}],
                    "questions": [LEAF]}, None
        finally:
            if reasoner_id == slow:
                finished.set()

    monkeypatch.setattr(C, "run_ground_and_ask", ground_and_ask)
    monkeypatch.setattr(C, "_is_alive_finalized", lambda r: not r.get("dropped") and not r.get("error"))
    compiler = C.WorldsCompiler(model="m", vllm_url="http://serve.invalid", api_key="k", launch_l=3, keep_m=1)
    monkeypatch.setattr(compiler, "_tool_context", lambda turn: None)
    workdir = CompileWorkdir(tmp_path, 0)
    plan = {"target_noun": "car", "sam_concepts": [{"class": "car", "role": "target"}]}
    turn = C._Turn(inp=None, instruction="car", n=3, seed_base=0, workdir=workdir)
    interpreted = C._Interpreted(
        outputs={i: SimpleNamespace(plan=plan) for i in (1, 2)},
        reasoners=[{"reasoner_id": 0, "error": "interpret: no plan"}]
        + [{"reasoner_id": i, "parse_tree": {"target_noun": "car"}} for i in (1, 2)],
        faults={})
    records = compiler._phase_ground_and_ask(turn, interpreted, sam_concept_union=["car"], delta_intel=None)
    return records, workdir, finished


@pytest.mark.parametrize("slow", [1, 2])
def test_the_race_is_recorded_beside_its_records(tmp_path, monkeypatch, slow):
    records, workdir, _finished = _race(tmp_path, monkeypatch, slow=slow)
    race = json.loads((workdir.turn_root() / "race.json").read_text())["ground_and_ask"]
    kept, culled = 3 - slow, slow
    assert race["cancelled_reasoners"] == [culled]
    assert set(race) == {"n_launch", "valid_durations_ms", "finish_order", "cancelled_indices",
                         "cancelled_reasoners", "reason"}
    assert (race["finish_order"], race["reason"], race["n_launch"]) == ([kept], "first_m", 2)
    assert records[culled]["dropped_reason"] == race["reason"]


def test_a_straggler_finishing_after_the_cull_leaves_its_record_culled(tmp_path, monkeypatch):
    records, workdir, finished = _race(tmp_path, monkeypatch, slow=2)
    assert (records[2]["dropped"], records[2]["dropped_reason"]) == (True, "first_m")

    assert finished.wait(5.0)
    for thread in threading.enumerate():
        if thread.name == "ground_and_ask_1":
            thread.join(5.0)
    on_disk = json.loads((workdir.turn_root() / "finalized" / "r2.json").read_text())
    assert (on_disk["dropped"], on_disk["dropped_reason"]) == (True, "first_m")
