"""A compile the serve cost Reasoners is infra when none survives, and says so when some do.

Interpret has no stage-level retry, so a Reasoner whose one call outlasts the
transport's retries is lost. With four of the control's five Reasoners lost
that way: when the fifth fails on its own output, no Reasoner survives and
the attempt is the infrastructure's (``infra``, re-queued), never a scored
``no_plans`` zero; when the fifth succeeds, the episode flies on one
Reasoner, scored, and its row says the serve cost it four
(``metrics.reasoners_lost_to_transport``). Vacuity floor: the four lost
Reasoners are the four the serve refused.
"""

from __future__ import annotations

import threading

import pytest

import worlds.llm.http as http
from benchmarks.citynav.analysis import rows as _rows
from benchmarks.citynav.run import cli

@pytest.mark.parametrize("fifth", ["own_failure", "succeeds"])
def test_four_of_five_lost_to_the_serve_at_interpret(wire, monkeypatch, fifth):
    monkeypatch.setattr(http, "_back_off", lambda _d, _c: None)
    good = wire.serve.interpret
    lock, lost, refused = threading.Lock(), set(), []

    def interpret(body):
        # The first four Reasoners to call are the serve's to lose, every retry.
        seed = body.get("seed")
        with lock:
            if seed in lost or len(lost) < 4:
                lost.add(seed)
                refused.append(seed)
                return 503
        if fifth == "own_failure":
            return {"role": "assistant", "content": "", "reasoning_content": "ran out"}
        return good(body)

    wire.serve.script["interpret"] = interpret
    wire.run()
    rows, undecodable = _rows.read_ledger(wire.out / "episodes.jsonl")
    assert undecodable == 0
    (row,) = rows
    assert len(lost) == 4 and set(refused) == lost and len(refused) > len(lost)
    if fifth == "own_failure":
        assert row["status"] == "infra" and row["error"] == "CompileInfraError"
        assert cli._done_ids(wire.out) == set()
    else:
        assert row["status"] == "ok"
        assert row["metrics"]["reasoners_lost_to_transport"] == 4
