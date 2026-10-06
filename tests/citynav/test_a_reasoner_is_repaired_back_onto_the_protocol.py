"""A Reasoner that strays off the protocol is told what to fix, and the episode flies on.

A reply can miss the wire protocol its stage asks for; the orchestrator
answers each miss with one ``[Repair]`` turn naming what to fix
(``repair_turns.py``). In Ground: an empty turn (the output budget spent
inside ``<think>``), a call written as prose, text where a call was due, and
a lookup repeated with the same arguments (answered with the result it
already had). In Ask: a tour plan whose question and observation name an
object the Reasoner never grounded, re-asked with that id named. Every
Reasoner here strays the same way once at each site, and the episode still
commits the building the instruction names. Driven through ``worlds-bench``
with only the two endpoints faked (the ``wire`` fixture).
"""

from __future__ import annotations

import json

from tests.citynav.conftest import TARGET_NAME
from tests.wire import _feature_ids, _tool_call
from benchmarks.citynav.analysis import rows as _rows


def _since_packet(messages: list[dict]) -> list[dict]:
    """The turns after the stage's own packet: the last user turn that is
    not a ``[Repair]``."""
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        if m.get("role") == "user" and not str(m.get("content") or "").startswith("[Repair]"):
            return messages[i + 1:]
    return list(messages)


def _repairs(messages: list[dict]) -> list[str]:
    return [str(m.get("content")) for m in messages
            if m.get("role") == "user" and str(m.get("content") or "").startswith("[Repair]")]


def _straying_ground(body: dict) -> dict:
    """Ground, straying once each way before it grounds and finishes."""
    turns = _since_packet(body.get("messages") or [])
    n_repairs = len(_repairs(turns))
    looked_up = [m.get("name") for m in turns if m.get("role") == "tool"]
    search = _tool_call("search_features", {"query": TARGET_NAME})
    if n_repairs == 0:
        return {"role": "assistant", "content": "", "reasoning_content": "thinking all budget away"}
    if n_repairs == 1:
        return {"role": "assistant", "content": f"Next I will call search_features(query='{TARGET_NAME}')."}
    if n_repairs == 2:
        return {"role": "assistant", "content": "I am still weighing the instruction."}
    if n_repairs == 3:  # look it up, then look it up again
        return {"role": "assistant", "content": "", "tool_calls": [search]}
    if "get_feature_context" not in looked_up:
        found = [fid for m in turns if m.get("name") == "search_features"
                 for fid in _feature_ids(str(m.get("content") or ""))]
        return {"role": "assistant", "content": "",
                "tool_calls": [_tool_call("get_feature_context", {"feature_id": found[0]})]}
    return {"role": "assistant", "content": "", "tool_calls": [_tool_call("done_querying", {})]}


def test_each_stray_is_repaired_and_the_episode_commits(wire):
    serve = wire.serve
    good_ask = serve.ask

    def straying_ask(body: dict) -> dict:
        if _repairs(_since_packet(body.get("messages") or [])):
            return good_ask(body)
        plan = json.loads(good_ask(body)["content"])
        plan["questions"][0]["referent_fid"] = "buildings_999"
        plan["observations"][0]["target_fid"] = "buildings_999"
        return {"role": "assistant", "content": json.dumps(plan), "reasoning_content": "plan"}

    serve.script["ground"] = _straying_ground
    serve.script["ask"] = straying_ask
    assert wire.run() == 0

    (row,), _ = _rows.read_ledger(wire.out / "episodes.jsonl")
    assert (row["status"], row["commit_fid"], row["commit_path"]) == ("ok", "buildings_1", "judge")

    finished = [b for b in serve.bodies("ground")
                if b["messages"][-1].get("role") == "tool" and b["messages"][-1].get("name") == "get_feature_context"]
    assert finished, "no Reasoner finished Ground"
    told = _repairs(_since_packet(finished[0]["messages"]))
    assert len(told) == 4
    assert "returned no committed output" in told[0] and "done_querying" in told[0]
    assert "described tool calls in prose" in told[1] and "search_features(query=" in told[1]
    assert "Stage 2 expects a tool call" in told[2]
    assert "You re-issued tool call(s) you already executed this stage" in told[3]
    assert "cached result:" in told[3]

    reasked = [b for b in serve.bodies("ask") if _repairs(_since_packet(b["messages"]))]
    assert reasked, "no Reasoner was re-asked"
    (ask_repair,) = _repairs(_since_packet(reasked[0]["messages"]))
    assert "buildings_999" in ask_repair
