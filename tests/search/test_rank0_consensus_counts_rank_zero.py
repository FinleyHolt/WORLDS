"""The rank-0 consensus tier counts the candidates the Reasoners ranked first.

Rank 0 is a Reasoner's best candidate, and a falsy-zero default read it as
"no rank": the tier found no rank-0 candidate in any episode and fell
through to the pre-flight floor. Two Reasoners lead with ``building_1`` and
one with ``building_2``, so the consensus is ``building_1``; a tie on votes
goes to the lowest Reasoner id.
"""

from __future__ import annotations

from types import SimpleNamespace

from worlds.search.reasoning.judge import rank0_consensus


def _cand(fid: str, rank: int) -> dict:
    return {"target_fid": fid, "rank": rank, "question_verdicts": []}


def test_the_most_common_rank0_candidate_is_committed():
    blocks = SimpleNamespace(alive_reasoner_candidates={
        0: [_cand("building_2", 0), _cand("building_1", 1)],
        1: [_cand("building_1", 0), _cand("building_2", 1)],
        2: [_cand("building_1", 0)],
    })
    assert rank0_consensus(blocks) == "building_1"


def test_a_tie_goes_to_the_lowest_reasoner_not_the_lowest_id():
    blocks = SimpleNamespace(alive_reasoner_candidates={
        3: [_cand("building_4", 0)],
        1: [_cand("building_9", 0)],
    })
    assert rank0_consensus(blocks) == "building_9"


def _verdicts(*kinds: str) -> list[dict]:
    return [{"question_id": f"q{i}", "verdict": k, "evidence": "e"} for i, k in enumerate(kinds)]


def test_a_tie_on_votes_goes_first_to_the_more_strongly_supported():
    """Two Reasoners each lead with a different building: the one whose
    candidates carry more ``strongly_supports`` verdicts, counted over every
    rank, wins before the lowest Reasoner id is read."""
    blocks = SimpleNamespace(alive_reasoner_candidates={
        0: [{**_cand("building_1", 0), "question_verdicts": _verdicts("weakly_supports", "neutral")},
            {**_cand("building_2", 1), "question_verdicts": _verdicts("strongly_supports")}],
        1: [{**_cand("building_2", 0), "question_verdicts": _verdicts("strongly_supports", "weakly_supports")}],
    })
    assert rank0_consensus(blocks) == "building_2"


def test_three_way_ties_walk_both_tie_breaks():
    blocks = SimpleNamespace(alive_reasoner_candidates={
        2: [{**_cand("building_a", 0), "question_verdicts": _verdicts("strongly_supports")}],
        5: [{**_cand("building_c", 0), "question_verdicts": _verdicts("strongly_supports")}],
        4: [{**_cand("building_b", 0), "question_verdicts": _verdicts("neutral")}],
    })
    assert rank0_consensus(blocks) == "building_a"
    blocks.alive_reasoner_candidates[2][0]["question_verdicts"] = []
    assert rank0_consensus(blocks) == "building_c"


def test_only_a_lists_first_rank_zero_counts():
    """A list carrying two rank-0 entries votes once, for its first."""
    blocks = SimpleNamespace(alive_reasoner_candidates={
        0: [_cand("building_x", 0), _cand("building_y", 0)],
        1: [_cand("building_y", 0)],
    })
    # x: 1 vote, y: 1 vote; no verdicts; both first ranked by Reasoner 0's
    # list, x first in it.
    assert rank0_consensus(blocks) == "building_x"


def test_no_ranked_candidate_is_no_consensus():
    assert rank0_consensus(SimpleNamespace(alive_reasoner_candidates={0: []})) == ""
