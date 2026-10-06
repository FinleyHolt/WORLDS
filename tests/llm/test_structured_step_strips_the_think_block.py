"""A structured step reads its JSON past the model's leaked think block.

The three shapes the headline logs carry (a ``</think>`` close, a
``</thinking>`` close, prose after the object) all yield the object; plain
JSON passes through unchanged; content with no object still raises, so a
truly empty answer stays a broken reasoner. Both structured steps, the
Reasoner's and the Examiner's, read their answer through it, over a scripted
transport.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from worlds.llm.structured_json import parse_structured_json

_OBJ = {"target_noun": "car", "rough_plan": "find the red car on Mill Road"}
_JSON = json.dumps(_OBJ)


@pytest.mark.parametrize(
    "text",
    [
        _JSON,
        "<think>\nAnchor: Mill Road. Target: red car.\n</think>\n\n" + _JSON,
        "<think>\nPlan: roads, then cars.\n</thinking>" + _JSON,
        _JSON + "\n\nThat is my plan.",
        "<think>\nnested {braces} in prose\n</think>\n" + _JSON + " trailing",
        "  \n" + _JSON,
    ],
    ids=["plain", "think", "thinking-typo", "extra-data", "think-then-extra", "leading-ws"],
)
def test_the_object_is_read(text: str):
    assert parse_structured_json(text) == _OBJ


@pytest.mark.parametrize("text", ["", "<think>\nonly thinking\n</think>\n", "no object here"])
def test_no_object_still_raises(text: str):
    with pytest.raises(json.JSONDecodeError):
        parse_structured_json(text)


@pytest.fixture
def served(monkeypatch):
    """Both agents' transport answers ``served.text``; prompts fit the window."""
    import worlds.search.reasoning.examiner_agent as examiner_agent
    import worlds.search.reasoning.reasoner_agent as reasoner_agent
    from worlds.llm.http import _RawResponse
    from worlds.search.llm import compactor

    holder = SimpleNamespace(text="")

    def transport(_url, _key, **_body):
        return _RawResponse({"choices": [{"message": {"content": holder.text}, "finish_reason": "stop"}]})

    monkeypatch.setenv("SEARCH_SAMPLING_REASONING_EFFORT", "0.99")
    monkeypatch.setattr(compactor, "_estimate_input_tokens", lambda messages, model, **_k: 100)
    monkeypatch.setattr(reasoner_agent, "_chat_completions_raw", transport)
    monkeypatch.setattr(examiner_agent, "_chat_completions_raw", transport)
    return holder


def _agents():
    from worlds.search.reasoning.examiner_agent import ExaminerAgent
    from worlds.search.reasoning.reasoner_agent import Reasoner

    reasoner = Reasoner(vllm_url="http://serve.invalid/v1", model="m")
    examiner = ExaminerAgent(vllm_url="http://serve.invalid/v1", model="m", system_prompt="s")
    for agent in (reasoner, examiner):
        agent.append_user("plan")
    return {"reasoner": reasoner, "examiner": examiner}


@pytest.mark.parametrize("agent", ["reasoner", "examiner"])
def test_both_structured_steps_read_the_object_past_a_leaked_think_block(served, agent):
    served.text = "<think>\nAnchor: Mill Road.\n</thinking>" + _JSON + "\n\nThat is my plan."
    a = _agents()[agent]
    assert a.step_structured({"type": "object"}) == _OBJ
    assert a.messages[-1]["role"] == "assistant"


@pytest.mark.parametrize("agent", ["reasoner", "examiner"])
@pytest.mark.parametrize("text", ["", "<think>\nonly thinking\n</think>\n", "no object here"])
def test_both_structured_steps_raise_on_an_answer_with_no_object(served, agent, text):
    served.text = text
    with pytest.raises(ValueError):
        _agents()[agent].step_structured({"type": "object"})
