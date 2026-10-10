"""A tool call joins an agent's history only with arguments the serve can template.

The serve's chat template renders ``arguments|items``: it ``json.loads`` the
string and refuses the request (a 400) when that fails or is not a mapping.
``tool_choice="auto"`` engages no grammar, so a model can emit any of those,
and one such call kept in the history gets every later request of that
conversation refused. The Reasoner and the Examiner take their turns through
one chat loop, which stores every call's arguments as a JSON object: a
malformed body or a non-object becomes ``{}``, and a well-formed object is
kept, re-serialised. The Examiner is held to it through a whole scoring call: the request after the
malformed call carries only arguments that parse to a mapping.
"""

from __future__ import annotations

from types import SimpleNamespace

import json

import pytest

import worlds.search.reasoning.chat_agent as chat_agent
from worlds.llm.http import _response_namespace
from worlds.search.llm import compactor
from worlds.search.llm.tools import OPENAI_GRAPH_TOOLS, ToolContext
from worlds.search.reasoning import examiner_agent as ex
from worlds.search.reasoning.examiner_agent import ExaminerAgent
from worlds.search.reasoning.packets import DONE_GRADING_TOOL
from worlds.search.reasoning.reasoner_agent import Reasoner
from worlds.sws.graph.model import ObjectGraph

# Every call samples under the served model's card (``worlds.llm.sampling``).
pytestmark = pytest.mark.usefixtures("served_spec")


#: What the model sent, and what the history keeps.
SENT_AND_KEPT = [
    ('{"query": "Timet"', "{}"),                                   # malformed JSON
    ("[1, 2]", "{}"),                                              # JSON, not an object
    ("", "{}"),                                                    # empty
    ('{"feature_id":"buildings_1"}', '{"feature_id": "buildings_1"}'),  # an object, re-serialised
]


def _call(i: int, name: str, arguments: str) -> dict:
    return {"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": arguments}}


def _reply(content: str = "", tool_calls: list | None = None) -> SimpleNamespace:
    return _response_namespace({
        "choices": [{"message": {"content": content, "tool_calls": tool_calls or []},
                     "finish_reason": "tool_calls" if tool_calls else "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
    })


class _Transport:
    def __init__(self, answers: list[SimpleNamespace]) -> None:
        self.answers = list(answers)
        self.bodies: list[dict] = []

    def __call__(self, _url, _key, **body):
        self.bodies.append(body)
        return self.answers.pop(0)


@pytest.fixture(autouse=True)
def _prompts_fit(monkeypatch):
    monkeypatch.setenv("SEARCH_SAMPLING_REASONING_EFFORT", "0.99")
    monkeypatch.setattr(compactor, "estimate_input_tokens", lambda messages, model, **_k: 1_000)
    monkeypatch.setattr(compactor, "served_window", lambda: 262_144)


def _malformed_turn() -> SimpleNamespace:
    names = ["search_features", "get_feature_context", "search_features", "get_feature_context"]
    return _reply(tool_calls=[_call(i, name, sent)
                              for i, (name, (sent, _kept)) in enumerate(zip(names, SENT_AND_KEPT))])


def _templatable(body: dict) -> bool:
    """Every tool call the request carries has arguments the serve's template
    can render: a JSON object."""
    for m in body["messages"]:
        for tc in m.get("tool_calls") or []:
            try:
                if not isinstance(json.loads(tc["function"]["arguments"]), dict):
                    return False
            except json.JSONDecodeError:
                return False
    return True


@pytest.mark.parametrize("make", [
    lambda: Reasoner(vllm_url="http://serve.invalid/v1", model="m", examiner_enabled=True),
    lambda: ExaminerAgent(vllm_url="http://serve.invalid/v1", model="m", system_prompt="s",
                          timeout=1800.0),
], ids=["reasoner", "examiner"])
def test_each_agent_keeps_only_object_arguments(monkeypatch, make):
    transport = _Transport([_malformed_turn(), _reply("done")])
    monkeypatch.setattr(chat_agent, "chat_completions_raw", transport)
    agent = make()
    agent.append_user("go")
    tools = OPENAI_GRAPH_TOOLS + [DONE_GRADING_TOOL]

    turn = agent.step_tools(tools)
    kept = [tc["function"]["arguments"] for tc in agent.messages[-1]["tool_calls"]]
    assert kept == [k for _sent, k in SENT_AND_KEPT]
    assert [tc["function"]["arguments"] for tc in turn["tool_calls"]] == kept

    for tc in turn["tool_calls"]:
        agent.append_tool_result(tc["id"], tc["function"]["name"], {"error": "no such feature"})
    agent.step_tools(tools)
    assert _templatable(transport.bodies[-1])


def test_the_examiner_sends_no_malformed_call_after_one_is_made(monkeypatch):
    """Through a whole scoring call: the turn after the malformed calls, and
    the verdict commit, carry only templatable arguments; the verdict stands."""
    verdict = {"reasoning": "seen", "predicates_passed": ["red?"], "predicates_failed": [],
               "predicates_unknown": [], "confidence": 0.7, "satisfying_fid": None}
    done = _reply(tool_calls=[_call(9, "done_grading", "{}")])
    transport = _Transport([_malformed_turn(), done, _reply(json.dumps(verdict))])
    monkeypatch.setattr(chat_agent, "chat_completions_raw", transport)
    ctx = ToolContext(cell_size_m=2.0, tile_name="t::malformed-call",
                      graph=ObjectGraph(nodes={}, edges={}, cell_size_m=2.0))
    bundle = ex.ExaminerBundle(operator_intel="the red roof", candidate_fid="buildings_1",
                               required_predicates=["red?"])

    out = ex.score_one_candidate(bundle=bundle, ctx=ctx, model="m", vllm_url="http://serve.invalid/v1", api_key="EMPTY", timeout=60.0)

    # Vacuity floor: the calls as the model sent them would be refused.
    sent = {"messages": [{"tool_calls": [{"function": {"arguments": s}} for s, _k in SENT_AND_KEPT]}]}
    assert not _templatable(sent)
    assert len(transport.bodies) == 3
    assert all(_templatable(body) for body in transport.bodies[1:])
    assert out.predicates_passed == ["red?"] and out.n_tool_turns == 2


def test_a_structured_reply_that_is_not_an_object_is_refused(monkeypatch):
    """A structured step holds the reply to a JSON object, as the Judge's
    history-free call does: an array is no plan."""
    monkeypatch.setattr(chat_agent, "chat_completions_raw", _Transport([_reply("[1, 2]")]))
    reasoner = Reasoner(vllm_url="u", model="m", examiner_enabled=True)
    reasoner.append_user("plan")
    with pytest.raises(ValueError, match="no JSON object"):
        reasoner.step_structured({"type": "object"}, schema_name="stage1_plan")
