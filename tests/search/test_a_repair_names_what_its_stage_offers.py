"""A ``[Repair]`` turn points only at what its stage offers.

Ask offers no tool, so its grounded-set repair names the ids the Reasoner's
own Ground calls returned; the stop round's duplicate-call repair names the
stop round's answers; an empty Find answers a colour-only query ("white")
with an empty list; and the JSON repair's example names a key a schema has.
Vacuity floor: Ground's duplicate-call repair points at ``done_querying``.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

from worlds.search.reasoning import packets
from worlds.search.reasoning.repair import RepairFinding, RepairPolicy, render_repair_message
from worlds.search.reasoning.repair_turns import (
    ASK_GROUNDING_POLICY,
    ask_grounding_findings,
    leader_invalid_findings,
)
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
        candidate_drops=[],
        grounded_fids={"buildings_1", "roads_0"},
    )
    message = render_repair_message(policy=ASK_GROUNDING_POLICY, findings=findings)
    assert "search_features" not in message and "runtime graph" not in message
    assert "Stage 2" in message and "buildings_1, roads_0" in message and "buildings_9" in message


def test_asks_repair_lists_only_real_fids_and_names_every_missing_field():
    ungrounded = {"id": "q_red", "reason": "leaf_referent_fid_not_grounded", "referent_fid": "buildings_9"}
    missing = {"id": "q_roof", "reason": "leaf_missing_referent_fid"}
    for drops in ([ungrounded, missing], [missing, ungrounded]):
        findings = ask_grounding_findings(question_drops=drops, observation_drops=[],
                                          candidate_drops=[], grounded_fids={"buildings_1"})
        message = render_repair_message(policy=ASK_GROUNDING_POLICY, findings=findings)
        assert "q_roof" in message and "``referent_fid``" in message and "buildings_9" in message
        assert "Offending fids: buildings_9, q_roof" not in message
        # Either order gets the grounded-set framing, with the missing field listed.
        assert "Offending fids: buildings_9\n" in message and "Stage 2" in message, message
        assert "missing a required field" not in message


def test_a_rejected_leaders_repair_carries_only_what_it_names():
    drops = [{"role": "leader", "reason": "target_fid_not_grounded", "target_fid": "buildings_9"},
             {"role": "alternative", "reason": "target_fid_not_grounded", "target_fid": "roads_7"}]
    (finding,) = leader_invalid_findings(drops=drops, grounded=["buildings_1"])
    assert finding.offender_value == "buildings_9"
    assert finding.context == {"grounded": ["buildings_1"], "lookup": True}


def _duplicate_repair(terminal: str) -> str:
    agent = _Agent()
    history = DispatchHistory()
    args = {"query": "Timet"}
    history.remember("search_features", args, [{"id": "buildings_1"}])
    ctx = SimpleNamespace(dispatch_state={"call": 0, "seen": {}})
    dispatch_tool_calls(agent, [_call("search_features", args)], ctx=ctx,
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
        "buildings_1": {"feature": {"name": "White Hall"}, "category": "buildings"}},
        dispatch_state={"call": 0, "seen": {}})
    dispatch_tool_calls(agent, [_call("search_features", {"query": "white"})], ctx=ctx,
                        extra_dispatch={"search_features": lambda args: []})
    assert agent.results == [[]]
    assert "returned the note row" in " ".join(packets.build_tools_packet(examiner_enabled=True).split())


def test_the_json_repair_names_no_key_a_schema_lacks():
    message = render_repair_message(
        policy=RepairPolicy(template="json-malformed"),
        findings=[RepairFinding(kind="json_malformed", explanation="Expecting ','")],
    )
    assert '("reason": "…" not reason": "…")' in message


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
    assert "buildings_1" in empty
