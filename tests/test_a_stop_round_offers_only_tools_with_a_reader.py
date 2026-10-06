"""A Reasoner's stop round offers only the tools whose output something reads.

``submit_high_level_scores`` recorded per-leaf ordinal scores that no
reader ever consumed, while the stop packet told the model they would be
composed up its question tree at tour end. The round offers the read-only
graph tools and ``record_evidence``, whose last commit the Judge reads, and
the packet names no other call.
"""

from __future__ import annotations

from worlds.search.reasoning import reasoner_loop
from worlds.search.reasoning.stage_prompts import build_stop_decision_packet


class _Reasoner:
    def __init__(self):
        self.messages: list[dict] = []
        self.offered: list[list[str]] = []

    def append_user(self, content):
        self.messages.append({"role": "user", "content": content})

    def step_tools(self, tools, tool_choice):
        self.offered.append(sorted(t["function"]["name"] for t in tools))
        return {"kind": "text", "content": "nothing here moves my ranking"}


def test_the_round_offers_the_graph_tools_and_record_evidence():
    reasoner = _Reasoner()
    reply = reasoner_loop.advance_reasoner_one_round(
        reasoner=reasoner, user_message="packet", ctx=None, rid_tag="r0",
    )
    assert reply.kind == "carry_on"
    assert reasoner.offered == [["get_feature_context", "record_evidence", "search_features"]]


def test_the_packet_names_no_scores_call():
    packet = build_stop_decision_packet(
        stop_id="stop_000", pose_xy=(0.0, 0.0), alt_m=120.0, heading_deg=0.0, step_idx=0,
        observations_with_verdicts=[],
    )
    assert "submit_high_level_scores" not in packet
    assert "record_evidence" in packet
