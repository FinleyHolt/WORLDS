"""A ``[Repair]`` turn points only at what its stage offers.

Ask's grounded-set repair told the model to find an id "with
``search_features``" though Ask offers no tool and holds the plan to the ids
the Reasoner's own Ground calls returned; the stop round's duplicate-call
repair told it to "call ``done_querying`` and commit the tour plan", which
the stop round does not offer; an empty Find answered a colour-only query
("white") with a "did you mean" list calling the word a typo and pointing at
a ``submit_resolution_receipt`` that does not exist; and the JSON repair's
example named a ``transforms`` key no schema has. Vacuity floor: Ground's
duplicate-call repair still points at ``done_querying``.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

from worlds.search.reasoning import packets
from worlds.search.reasoning.repair import RepairFinding, RepairPolicy, render_repair_message
from worlds.search.reasoning.repair_turns import ASK_GROUNDING_POLICY, ask_grounding_findings
from worlds.search.reasoning.tool_dispatch import DispatchHistory, dispatch_tool_calls


class _Agent:
    def __init__(self) -> None:
        self.results: list = []
        self.repairs: list[str] = []

    def append_tool_result(self, tool_call_id: str, name: str, result) -> None:
        self.results.append(result)

    def append_repair(self, message: str) -> None:
        self.repairs.append(message)


def _call(name: str, args: dict) -> dict:
    return {"id": "c1", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def test_asks_grounded_set_repair_names_no_tool_and_the_reasoners_own_ids():
    findings = ask_grounding_findings(
        question_drops=[{"id": "q1", "reason": "leaf_referent_fid_not_grounded",
                         "referent_fid": "buildings_9"}],
        observation_drops=[{"reason": "target_fid_not_grounded", "target_fid": "buildings_9"}],
        grounded_fids={"buildings_1", "roads_0"},
    )
    message = render_repair_message(policy=ASK_GROUNDING_POLICY, findings=findings)
    assert "search_features" not in message and "runtime graph" not in message
    assert "Stage 2" in message and "buildings_1, roads_0" in message and "buildings_9" in message


def _duplicate_repair(terminal: str) -> str:
    agent = _Agent()
    history = DispatchHistory()
    args = {"query": "Timet"}
    history.remember("search_features", args, [{"id": "buildings_1"}])
    dispatch_tool_calls(agent, [_call("search_features", args)], ctx=None,
                        dispatch_history=history, terminal_tool_names=frozenset({terminal}))
    (repair,) = agent.repairs
    return repair


def test_the_stop_rounds_duplicate_call_repair_names_the_stop_rounds_answers():
    repair = _duplicate_repair("record_evidence")
    assert "record_evidence" in repair and "carry on" in repair
    assert "done_querying" not in repair and "tour plan" not in repair


def test_grounds_duplicate_call_repair_still_names_done_querying():
    repair = _duplicate_repair("done_querying")
    assert "done_querying" in repair and "record_evidence" not in repair


def test_an_empty_find_reads_as_empty_and_names_no_receipt_tool():
    agent = _Agent()
    ctx = SimpleNamespace(_feature_index={
        "buildings_1": {"feature": {"name": "White Hall"}, "category": "buildings"}})
    dispatch_tool_calls(agent, [_call("search_features", {"query": "white"})], ctx=ctx,
                        extra_dispatch={"search_features": lambda args: []})
    assert agent.results == [[]]
    assert "submit_resolution_receipt" not in packets.build_tools_packet()
    assert "did_you_mean" not in packets.build_tools_packet()
    assert "returned the note row" in " ".join(packets.build_tools_packet().split())


def test_the_json_repair_names_no_key_a_schema_lacks():
    message = render_repair_message(
        policy=RepairPolicy(template="json-malformed"),
        findings=[RepairFinding(kind="json_malformed", explanation="Expecting ','")],
    )
    assert "transforms" not in message and '("reason": "…" not reason": "…")' in message


def test_grounds_repairs_count_turns_and_leave_the_lookups_ground_asks_for():
    """Ground's nudge counts tool turns (a turn may carry many calls); its
    empty-turn repair does not forbid the Inspect lookups wave 2 makes on
    grounded ids; and no empty-turn repair calls a draft in the thinking
    inert, since a draft fires when no call follows ``</think>``."""
    from worlds.search.reasoning.repair_turns import (
        GROUND_EMPTY_POLICY, ground_empty_findings, ground_nudge_findings)

    (nudge,) = ground_nudge_findings(3, ["buildings_1"])
    assert nudge.explanation.startswith("You have taken 3 tool turns this stage.")
    empty = render_repair_message(policy=GROUND_EMPTY_POLICY,
                                  findings=ground_empty_findings(["buildings_1"]))
    assert "buildings_1" in empty and "look them up again" not in empty
    assert "Only what you emit after </think> fires" not in empty
