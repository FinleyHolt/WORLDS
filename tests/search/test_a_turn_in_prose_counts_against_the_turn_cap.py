"""A turn answered in prose counts against the tool loop's turn cap.

The Examiner's grading and a Reasoner's Ground each run a tool loop capped
at a number of turns (``MAX_EXAMINER_TOOL_TURNS``, ``MAX_GROUND_TOOL_TURNS``).
A turn that answers in prose instead of a call gets a ``[Repair]`` turn and
counts as a turn like any other, so a model that never calls a tool reaches
the cap and moves on (the Examiner to its verdict, Ground to Ask) instead of
looping until the round's deadline. A transport stand-in counts the calls
and gives up well past the cap, so a loop that never ends fails here.
"""

from __future__ import annotations

from types import SimpleNamespace

import json

import pytest

from worlds.llm.http import _response_namespace
from worlds.search.llm import compactor
from worlds.search.llm.tools import ToolContext
from worlds.search.reasoning import chat_agent, ground
from worlds.search.reasoning import examiner_agent as ex
from worlds.sws.graph.model import ObjectGraph

# Every call samples under the served model's card (``worlds.llm.sampling``).
pytestmark = pytest.mark.usefixtures("served_spec")

QUESTION = "is the roof red?"


def _reply(content: str) -> SimpleNamespace:
    return _response_namespace({"choices": [{"message": {"content": content, "tool_calls": []}, "finish_reason": "stop"}],
                         "usage": {"prompt_tokens": 1, "completion_tokens": 1}})


def _ctx() -> ToolContext:
    return ToolContext(cell_size_m=2.0, tile_name="t::prose-turn-cap",
                       graph=ObjectGraph(nodes={}, edges={}, cell_size_m=2.0))


def _prose_only(monkeypatch, cap: int, verdict: dict | None = None) -> list[dict]:
    bodies: list[dict] = []

    def transport(_url, _key, **body):
        bodies.append(body)
        assert len(bodies) <= 3 * cap, f"still looping after {len(bodies)} calls"
        if verdict is not None and body.get("response_format"):
            return _reply(json.dumps(verdict))
        return _reply("It looks like the red-roofed hall to me.")

    monkeypatch.setenv("SEARCH_SAMPLING_REASONING_EFFORT", "0.99")
    monkeypatch.setattr(chat_agent, "chat_completions_raw", transport)
    # Every prompt fits: the sizing is the compactor's own test's subject.
    monkeypatch.setattr(compactor, "estimate_input_tokens", lambda messages, model, **_k: 1_000)
    monkeypatch.setattr(compactor, "served_window", lambda: 262_144)
    return bodies


def test_an_examiner_that_answers_in_prose_commits_at_the_cap(monkeypatch):
    verdict = {"reasoning": "red", "predicates_passed": [QUESTION], "predicates_failed": [],
               "predicates_unknown": [], "confidence": 0.8, "satisfying_fid": None}
    bodies = _prose_only(monkeypatch, ex.MAX_EXAMINER_TOOL_TURNS, verdict)
    bundle = ex.ExaminerBundle(operator_intel="the red roof", candidate_fid="buildings_1",
                               required_predicates=[QUESTION])
    out = ex.score_one_candidate(bundle=bundle, ctx=_ctx(), model="m", vllm_url="u", api_key="EMPTY", timeout=60.0)
    assert len(bodies) == ex.MAX_EXAMINER_TOOL_TURNS + 1
    assert out.predicates_passed == [QUESTION] and out.n_tool_turns == 0


def test_a_reasoner_that_grounds_in_prose_moves_on_at_the_cap(monkeypatch):
    from worlds.search.reasoning.reasoner_agent import Reasoner

    bodies = _prose_only(monkeypatch, ground.MAX_GROUND_TOOL_TURNS)
    grounded = ground.run_ground(Reasoner(vllm_url="u", model="m", examiner_enabled=True), ctx=_ctx(), rid_tag="r0",
                                n_anchors=1, examiner_enabled=True)
    assert len(bodies) == ground.MAX_GROUND_TOOL_TURNS
    assert grounded == set()
