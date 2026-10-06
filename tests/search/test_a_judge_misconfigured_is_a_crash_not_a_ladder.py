"""A Judge call that cannot be made is the method's crash, not a Judge with no answer.

The fallback ladder answers only for the model: an answer that stays
unparseable through its repair turns, a 4xx refusal, a terminal the schema
did not offer (``test_the_judge_and_examiner_one_layer_down.py``). A
configuration or programming error is not the model's: no reasoning effort
configured (the sampling helper refuses to ride the serve's default), or no
endpoint spec installed when the prompt is bounded to the served window.
It propagates out of ``judge_tour_end``, so the runner lands the episode
``crashed`` with its traceback instead of a quiet ladder commit. Vacuity
floor: with the effort set, the same pass reaches the transport, so the
raise below was the missing effort's.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tests.wire import map_object
from worlds.llm.endpoint_spec import EndpointDiscoveryError


@pytest.fixture
def loop(engine):
    built = engine([map_object("buildings_1", (10, 20), half=1)])
    built.state.reasoner_alive_rids = {0}
    built.state.reasoner_candidates = {0: [SimpleNamespace(
        target_fid="buildings_1", rank=0, prose_belief="", question_verdicts=[],
    )]}
    return built


def test_a_bounding_failure_propagates_and_no_ladder_commits(tmp_path, engine, loop, served):
    served(None)  # no discovery ran in this process
    with pytest.raises(EndpointDiscoveryError, match="no EndpointSpec installed"):
        loop.judge_tour_end(operator_intel="the building", workdir=tmp_path)
    assert engine.serve.roles() == []
    assert not (tmp_path / "flight" / "commit_decision.json").exists()


def test_a_missing_reasoning_effort_surfaces(tmp_path, engine, loop, monkeypatch):
    monkeypatch.delenv("SEARCH_SAMPLING_REASONING_EFFORT", raising=False)
    with pytest.raises(RuntimeError, match="SEARCH_SAMPLING_REASONING_EFFORT is unset"):
        loop.judge_tour_end(operator_intel="the building", workdir=tmp_path)
    assert engine.serve.roles() == []  # no request is sent without an effort
    assert not (tmp_path / "flight" / "commit_decision.json").exists()


def test_with_the_effort_set_the_same_pass_reaches_the_transport(tmp_path, engine, loop, monkeypatch):
    monkeypatch.setenv("SEARCH_SAMPLING_REASONING_EFFORT", "0.99")
    decision = loop.judge_tour_end(operator_intel="the building", workdir=tmp_path)
    (body,) = engine.serve.bodies("judge")
    assert body["reasoning_effort"] == "0.99"
    assert decision["commit_path"] == "judge"
