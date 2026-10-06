"""The harnesses close a pass through the loop's public seam.

The bench's post-sweep forced choice and a flight that ends with no commit
both count every Judge extension as spent, so the next Judge call offers
only ``submit_final_target``; they read the alive Reasoners the same way.
Spending raises the count to the config's cap and never lowers one already
past it.
"""

from __future__ import annotations

from types import SimpleNamespace


def test_spending_raises_the_count_to_the_cap_and_never_lowers_it(bare_search_loop):
    state = SimpleNamespace(judge_extension_count=0, reasoner_alive_rids={3, 0, 2})
    loop = bare_search_loop(state=state, _cfg=SimpleNamespace(judge_max_extensions=2))
    assert loop.judge_max_extensions == 2
    loop.spend_judge_extensions()
    assert state.judge_extension_count == 2
    state.judge_extension_count = 5
    loop.spend_judge_extensions()
    assert state.judge_extension_count == 5
    assert loop.alive_reasoner_ids() == [0, 2, 3]
