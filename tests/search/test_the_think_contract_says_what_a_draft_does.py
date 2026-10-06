"""The Ground packet's think contract says what a tool-call draft in the thinking does.

A turn that emits no call after ``</think>`` has a qwen3_coder envelope drafted
in its reasoning recovered and fired; a turn that does emit one fires that
call alone. So the contract served with the Ground packet tells the model to
commit after ``</think>`` and never calls a draft in the thinking inert.
"""

from __future__ import annotations

from tests.wire import MODEL_ID, _tool_call
from worlds.search.llm.tools import OPENAI_GRAPH_TOOLS
from worlds.search.reasoning.packets import DONE_QUERYING_TOOL, build_tools_packet
from worlds.search.reasoning.reasoner_agent import Reasoner

DRAFT = ("maybe <tool_call><function=search_features><parameter=query>Timet"
         "</parameter></function></tool_call> - no, first the roads")


def _turn(chat_serve, message: dict) -> dict:
    chat_serve.script["ground"] = lambda body: message
    reasoner = Reasoner(vllm_url=chat_serve.url, model=MODEL_ID)
    reasoner.append_user(build_tools_packet())
    return reasoner.step_tools(OPENAI_GRAPH_TOOLS + [DONE_QUERYING_TOOL])


def test_a_draft_fires_when_no_call_follows_the_thinking(chat_serve):
    event = _turn(chat_serve, {"role": "assistant", "content": "I should search next.",
                               "reasoning_content": DRAFT})
    (call,) = event["tool_calls"]
    assert (event["kind"], call["function"]["name"]) == ("tool_call", "search_features")


def test_a_call_after_the_thinking_fires_alone(chat_serve):
    event = _turn(chat_serve, {"role": "assistant", "content": "", "reasoning_content": DRAFT,
                               "tool_calls": [_tool_call("done_querying", {})]})
    assert [c["function"]["name"] for c in event["tool_calls"]] == ["done_querying"]


def test_the_contract_commits_after_the_thinking_and_calls_no_draft_inert():
    packet = " ".join(build_tools_packet().split())
    assert "commit by emitting the call on the tool-call channel after </think>" in packet
    for claim in ("does not execute", "draft tool-call XML", "Only what you emit"):
        assert claim not in packet, claim
