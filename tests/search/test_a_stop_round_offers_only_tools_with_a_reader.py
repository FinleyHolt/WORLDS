"""A Reasoner's stop round offers only the tools whose output something reads.

The round offers the read-only graph tools and ``record_evidence``, whose last commit the Judge reads, and
the packet names no other call.
"""

from __future__ import annotations

from worlds.search.reasoning import stop_round
from worlds.search.reasoning.packets import build_stop_decision_packet


class _Reasoner:
    def __init__(self):
        self.messages: list[dict] = []
        self.offered: list[list[str]] = []

    def append_user(self, content):
        self.messages.append({"role": "user", "content": content})

    def step_tools(self, tools):
        self.offered.append(sorted(t["function"]["name"] for t in tools))
        return {"kind": "text", "content": "nothing here moves my ranking"}


def test_the_round_offers_the_graph_tools_and_record_evidence():
    reasoner = _Reasoner()
    reply = stop_round.advance_reasoner_one_round(
        reasoner=reasoner, user_message="packet", ctx=None, grounded_fids=set(), listed_fids=(), valid_leaf_ids=set(), rid_tag="r0", max_tool_turns=6, examiner_enabled=True,
    )
    assert isinstance(reply, stop_round.CarryOnReply)
    assert reasoner.offered == [["get_feature_context", "record_evidence", "search_features"]]


def test_the_packet_names_record_evidence():
    packet = build_stop_decision_packet(
        stop_id="stop_000", pose_xy=(0.0, 0.0), alt_m=120.0, step_idx=0,
        observations_with_verdicts=[], examiner_enabled=True, questions=[], candidate_fids=[], sweep_by_fid={}, prior_extension_request=None, detections_in_view=[],
    )
    assert "record_evidence" in packet
