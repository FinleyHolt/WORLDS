"""A stop round whose transcript no compaction fits carries on.

When the compactor cannot bring a Reasoner's transcript under its budget
(``CompactionInfeasible``), the compile drops that one Reasoner and the
Examiner degrades to its defensive verdict; at a stop the Reasoner's round
ends as a carry-on (its last ranking stands) and the episode flies on,
rather than the error escaping the round and crashing the episode.
"""

from __future__ import annotations

from worlds.search.llm.compactor import CompactionInfeasible
from worlds.search.reasoning import stop_round


class _Overfull:
    def __init__(self) -> None:
        self.messages: list[dict] = []

    def append_user(self, content) -> None:
        self.messages.append({"role": "user", "content": content})

    def step_tools(self, tools):
        raise CompactionInfeasible("head + packet exceed the budget")


def test_a_round_no_compaction_fits_carries_on():
    reply = stop_round.advance_reasoner_one_round(
        reasoner=_Overfull(), user_message="packet", ctx=None, grounded_fids=set(), listed_fids=(), valid_leaf_ids=set(), rid_tag="r0", max_tool_turns=6, examiner_enabled=True)
    assert reply == stop_round.CarryOnReply(note="compaction_infeasible")
