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

# Every call samples under the served model's card (``worlds.llm.sampling``).
pytestmark = pytest.mark.usefixtures("served_spec")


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
    assert parse_structured_json(text) == (_OBJ, text)


def test_back_to_back_objects_yield_the_last():
    """At effort none the serve leaks the model's unconstrained draft into
    the content ahead of the grammar-held answer; the answer is the last."""
    assert parse_structured_json('{"answer": "26"}{"answer": 26}')[0] == {"answer": 26}
    assert parse_structured_json('{"answer": "26"}\n{"answer": 26} tail') == (
        {"answer": 26}, '{"answer": 26} tail')


@pytest.mark.parametrize("text", [
    '{"answer": "26",}{"answer": 26}',
    'draft: {x}\n{"answer": 26}',
    '{"a": [1, 2}{"answer": 26}',
    '{"answer": 2,}{"answer": "26"}{"answer": 26}',
], ids=["trailing-comma", "prose-brace", "unclosed-array", "bad-then-doubled"])
def test_a_draft_that_does_not_decode_is_skipped(text):
    """A leaked draft that is not valid JSON is skipped; the answer is the
    object that closes the content right after a closed one."""
    assert parse_structured_json(text) == ({"answer": 26}, '{"answer": 26}')


@pytest.mark.parametrize("text", [
    '{"a": [{"b": 1}, {"c',
    '{"plan": {"steps": [1]}, "target_noun": "ca',
    '<think>x</think>{"verdict": {"pass": true}, "conf',
    '{"terminal": "x", "rationale": "the "red" roof", "viewpoints_to_revisit": '
    '[{"target_fid": "buildings_7", "rationale": "see roof"}]}',
    '{"resolved_bindings": [{"name": "t", "candidates": ["buildings_2"]}], '
    '"questions": [{"id": "q1", "text": "is it red',
    '{"answer": 2,}{"answer": {"a": 1}, "b"',
    '{"answer": 2{"answer": 26}',
    '{"a": {"b": 1}, cut{"answer": 26}',
    '{"answer": 2{"answer": 26} note {"x": 1}',
    '{"answer": "26"}{"answer": 2',
    '{"answer": "26"}{"answer": 26,}',
    '{"verdict": "PASS"}{"verdict": "FAIL", "confid',
    '{"a": 1,}{"answer": 26}{"answer": 2',
    _JSON + " {broken",
], ids=["nested-cut", "plan-cut", "verdict-cut", "unescaped-quote", "ask-cut",
        "bad-draft-then-cut", "cut-draft", "nested-then-cut", "prose-brace-after",
        "draft-then-cut", "draft-then-malformed", "verdict-draft-then-cut",
        "bad-draft-held-then-cut", "answer-then-brace"])
def test_a_cut_off_or_malformed_answer_raises(text):
    """An answer that does not decode raises (into the step's repair or
    retry) rather than yielding an object nested inside it."""
    with pytest.raises(json.JSONDecodeError):
        parse_structured_json(text)


@pytest.mark.parametrize("text", ["", "<think>\nonly thinking\n</think>\n", "no object here"])
def test_no_object_still_raises(text: str):
    with pytest.raises(json.JSONDecodeError):
        parse_structured_json(text)


@pytest.fixture
def reply(monkeypatch):
    """Both agents' transport (the chat turn they share) answers
    ``reply.text``; prompts fit the window."""
    import worlds.search.reasoning.chat_agent as chat_agent
    from worlds.llm.http import _response_namespace
    from worlds.search.llm import compactor

    holder = SimpleNamespace(text="")

    def transport(_url, _key, **_body):
        return _response_namespace({"choices": [{"message": {"content": holder.text}, "finish_reason": "stop"}]})

    monkeypatch.setenv("SEARCH_SAMPLING_REASONING_EFFORT", "0.99")
    monkeypatch.setattr(compactor, "estimate_input_tokens", lambda messages, model, **_k: 100)
    monkeypatch.setattr(chat_agent, "chat_completions_raw", transport)
    return holder


def _agents():
    from worlds.search.reasoning.examiner_agent import ExaminerAgent
    from worlds.search.reasoning.reasoner_agent import Reasoner

    reasoner = Reasoner(vllm_url="http://serve.invalid/v1", model="m", examiner_enabled=True)
    examiner = ExaminerAgent(vllm_url="http://serve.invalid/v1", model="m", system_prompt="s",
                             timeout=1800.0)
    for agent in (reasoner, examiner):
        agent.append_user("plan")
    return {"reasoner": reasoner, "examiner": examiner}


@pytest.mark.parametrize("agent", ["reasoner", "examiner"])
def test_both_structured_steps_read_the_object_past_a_leaked_think_block(reply, agent):
    reply.text = "<think>\nAnchor: Mill Road.\n</thinking>" + _JSON + "\n\nThat is my plan."
    a = _agents()[agent]
    assert a.step_structured({"type": "object"}, schema_name="stage1_plan") == _OBJ
    assert a.messages[-1]["role"] == "assistant"


@pytest.mark.parametrize("agent", ["reasoner", "examiner"])
@pytest.mark.parametrize("draft", ['{"plan": "look"}', '{"plan": "lo",}', "draft: {x}\n"])
def test_the_history_keeps_the_grammar_held_answer_only(reply, agent, draft):
    """The draft a reply leaks ahead of its answer is not replayed to the
    model on the next request."""
    reply.text = draft + _JSON
    a = _agents()[agent]
    assert a.step_structured({"type": "object"}, schema_name="stage1_plan") == _OBJ
    assert a.messages[-1]["content"] == _JSON


@pytest.mark.parametrize("agent", ["reasoner", "examiner"])
@pytest.mark.parametrize("text", ["", "<think>\nonly thinking\n</think>\n", "no object here"])
def test_both_structured_steps_raise_on_an_answer_with_no_object(reply, agent, text):
    reply.text = text
    with pytest.raises(ValueError):
        _agents()[agent].step_structured({"type": "object"}, schema_name="stage1_plan")
