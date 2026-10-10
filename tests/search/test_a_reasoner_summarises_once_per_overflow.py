"""A Reasoner summarises its history once per overflow, and reads that summary until it overflows again.

When a Reasoner's history passes its compaction budget, one summarizer call
compacts it; the summary and the turns it kept are stored and stand in for
the compacted turns on every later call, with the turns appended since riding
after them. Only when that grows past the budget again is it summarised again,
the earlier summary with it. The token count is a character count here, so the
budget arithmetic needs no tokenizer.
"""

from __future__ import annotations

from types import SimpleNamespace

import json

import pytest

import worlds.search.reasoning.chat_agent as chat_agent
from worlds.llm.http import _response_namespace
from worlds.search.llm import compactor
from worlds.search.llm.tools import OPENAI_GRAPH_TOOLS
from worlds.search.reasoning.reasoner_agent import Reasoner

# Every call samples under the served model's card (``worlds.llm.sampling``).
pytestmark = pytest.mark.usefixtures("served_spec")


BUDGET = 4_000


def _size(messages, *, model, tools=None):
    return sum(len(json.dumps(m, default=str)) for m in messages)


def _response(message: dict) -> SimpleNamespace:
    return _response_namespace({"choices": [{"message": message, "finish_reason": "stop"}],
                         "usage": {"prompt_tokens": 1, "completion_tokens": 1}})


class _Serve:
    """The reasoning serve: a tool call per Reasoner turn, a numbered summary
    per summarizer call."""

    def __init__(self) -> None:
        self.turns: list[list[dict]] = []
        self.summaries: list[list[dict]] = []

    def reasoner(self, _url, _key, **body):
        self.turns.append(body["messages"])
        n = len(self.turns)
        return _response({"content": "", "tool_calls": [{
            "id": f"call_turn_{n}", "type": "function",
            "function": {"name": "search_features", "arguments": json.dumps({"query": f"q{n}"})}}]})

    def summarizer(self, _url, _key, **body):
        self.summaries.append(body["messages"])
        return _response({"content": f"summary #{len(self.summaries)}"})


@pytest.fixture
def serve(monkeypatch) -> _Serve:
    serve = _Serve()
    monkeypatch.setenv("SEARCH_SAMPLING_REASONING_EFFORT", "0.99")
    monkeypatch.setenv("SEARCH_COMPACT_REASONER_BUDGET", str(BUDGET))
    monkeypatch.setattr(compactor, "estimate_input_tokens", _size)
    monkeypatch.setattr(compactor, "served_window", lambda: 262_144)
    monkeypatch.setattr(compactor, "chat_completions_raw", serve.summarizer)
    monkeypatch.setattr(chat_agent, "chat_completions_raw", serve.reasoner)
    return serve


def _overflowing_reasoner() -> Reasoner:
    """Four long lookups, then three short ones: the history is over budget,
    and what a compaction keeps (the last three exchanges) is well under it."""
    reasoner = Reasoner(vllm_url="http://serve/v1", model="m",
                        messages=[{"role": "system", "content": "you reason"}], examiner_enabled=True)
    reasoner.append_user("find the red car")
    for i, size in enumerate([1_500] * 4 + [150] * 3):
        reasoner.messages.append({"role": "assistant", "content": "", "tool_calls": [{
            "id": f"call_old_{i}", "type": "function",
            "function": {"name": "search_features", "arguments": "{}"}}]})
        reasoner.append_tool_result(f"call_old_{i}", "search_features", "x" * size)
    return reasoner


def _summary_of(messages: list[dict]) -> str:
    (summary,) = [m["content"] for m in messages
                  if m["role"] == "user" and m["content"].startswith("[Compaction summary]")]
    return summary


def _turn(reasoner: Reasoner) -> None:
    event = reasoner.step_tools(OPENAI_GRAPH_TOOLS)
    for call in event["tool_calls"]:
        reasoner.append_tool_result(call["id"], "search_features", "y" * 150)


def test_turns_over_budget_read_the_one_summary(serve):
    reasoner = _overflowing_reasoner()
    for _ in range(4):
        _turn(reasoner)
        assert _size(reasoner.messages, model="m") > BUDGET

    assert len(serve.summaries) == 1
    assert [_summary_of(turn) for turn in serve.turns] == ["[Compaction summary]\nsummary #1"] * 4
    # The turns appended since the summary ride after it, whole.
    assert serve.turns[-1][-2:] == reasoner.messages[-4:-2]


def test_a_history_that_overflows_again_is_summarised_again_summary_and_all(serve):
    reasoner = _overflowing_reasoner()
    while len(serve.summaries) < 2:
        _turn(reasoner)
        assert len(serve.turns) < 40

    assert "summary #1" in serve.summaries[1][1]["content"]
    assert _summary_of(serve.turns[-1]) == "[Compaction summary]\nsummary #2"
    assert all(_size(turn, model="m") <= BUDGET for turn in serve.turns)


def test_a_history_undone_below_the_summary_drops_it(serve):
    reasoner = _overflowing_reasoner()
    before = len(reasoner.messages)
    _turn(reasoner)
    del reasoner.messages[before - 1:]          # the round, and a result the summary covered
    reasoner.append_tool_result("call_old_6", "search_features", "z" * 150)
    _turn(reasoner)

    assert len(serve.summaries) == 2
    assert "summary #1" not in serve.summaries[1][1]["content"]
    assert _summary_of(serve.turns[-1]) == "[Compaction summary]\nsummary #2"
    assert any(m.get("content") == "z" * 150 for m in serve.turns[-1])


def test_a_summary_the_ladder_compacts_again_is_kept_and_counted_once(serve, monkeypatch):
    """The second overflow's summarizer answers with nothing: the ladder
    keeps the summary it was handed (the instruction lives in it) and says
    what it dropped in that one message."""
    reasoner = _overflowing_reasoner()
    _turn(reasoner)
    monkeypatch.setattr(compactor, "chat_completions_raw",
                        lambda _u, _k, **_b: _response({"content": ""}))
    while len(serve.turns) < 12:
        _turn(reasoner)

    last = serve.turns[-1]
    notes = [m["content"] for m in last if m["role"] == "user"]
    assert len(notes) == 1 and notes[0].startswith("[Compaction summary]\nsummary #1")
    assert "[deterministic] dropped the" in notes[0]
    assert all(_size(turn, model="m") <= BUDGET for turn in serve.turns)
