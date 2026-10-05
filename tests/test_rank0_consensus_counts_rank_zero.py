"""The rank-0 consensus tier counts the candidates the Reasoners ranked first.

Rank 0 is a Reasoner's best candidate, and a falsy-zero default read it as
"no rank": the tier found no rank-0 candidate in any episode and fell
through to the pre-flight floor. Two Reasoners lead with ``building_1`` and
one with ``building_2``, so the consensus is ``building_1``; a tie on votes
goes to the lowest Reasoner id.
"""

from __future__ import annotations

from types import SimpleNamespace

from worlds.search.reasoning.judge import _rank0_consensus_fallback


def _cand(fid: str, rank: int) -> dict:
    return {"target_fid": fid, "rank": rank, "question_verdicts": []}


def test_the_most_common_rank0_candidate_is_committed():
    blocks = SimpleNamespace(alive_reasoner_candidates={
        0: [_cand("building_2", 0), _cand("building_1", 1)],
        1: [_cand("building_1", 0), _cand("building_2", 1)],
        2: [_cand("building_1", 0)],
    })
    out = _rank0_consensus_fallback(blocks)
    assert out["fallback"] == "rank0_consensus"
    assert out["target_fid"] == "building_1"


def test_a_tie_goes_to_the_lowest_reasoner():
    blocks = SimpleNamespace(alive_reasoner_candidates={
        3: [_cand("building_9", 0)],
        1: [_cand("building_4", 0)],
    })
    out = _rank0_consensus_fallback(blocks)
    assert (out["fallback"], out["target_fid"]) == ("rank0_consensus", "building_4")
