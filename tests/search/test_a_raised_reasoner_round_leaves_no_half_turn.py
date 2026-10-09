"""A Reasoner round that raises is taken back whole, as a cancelled one is.

The stop leaves the Reasoner's stop history and the turns the round began
leave its transcript, so a later round on that stop runs on the transcript
the Reasoner had before it. Vacuity floor: the raise really happened inside
the round, after its packet was appended, and the later round really runs.
"""

from __future__ import annotations

import pytest

from tests.wire import perceive_stop, reasoner_record
from tests.search.test_sweep_checks_claims_on_a_built_graph import FEATURES, GRID, LEAVES
import worlds.search.reasoning.stop_round as rounds


def test_a_raised_round_takes_back_its_stop_and_its_turns(engine, monkeypatch):
    loop = engine(features=FEATURES, origin=(1000.0, 2000.0), grid_shape=GRID,
                  reasoners=[reasoner_record(0, target_noun="building", questions=LEAVES, observations=[
                      {"target_fid": "buildings_0", "question_ids": ["r0::q1", "r0::q2"]}])])
    perceive_stop(loop, 0, [], center_xy=(1095.0, 2095.0), half_m=30.0, tile=engine.tile)
    prep = loop.advance_at_stop_prep(stop_id="stop_000", pose_xy=(1095.0, 2095.0), alt_m=90.0,
                                     heading_deg=0.0, observations=[], step_idx=0, frame_idx=0)
    reasoner = loop.state.reasoners[0]
    before = list(reasoner.messages)
    real = rounds.advance_reasoner_one_round
    began: list[int] = []

    def raises_once(**kw):
        monkeypatch.setattr(rounds, "advance_reasoner_one_round", real)
        kw["reasoner"].append_user(kw["user_message"])
        began.append(len(kw["reasoner"].messages))
        raise ValueError("a template that cannot render")

    monkeypatch.setattr(rounds, "advance_reasoner_one_round", raises_once)
    with pytest.raises(ValueError):
        loop.advance_at_stop_reasoner_for_rid(rid=0, prep_record=prep)
    assert began == [len(before) + 1]
    assert loop.state.reasoner_stop_history.get(0) == []
    assert reasoner.messages == before
    reply, _packet = loop.advance_at_stop_reasoner_for_rid(rid=0, prep_record=prep)
    assert reply is not None and loop.state.reasoner_stop_history[0] == ["stop_000"]
