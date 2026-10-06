"""The tools say what they could not find, and where a long feature ends.

An empty search names the query words no feature carries, so the caller
drops a word instead of the anchor; a feature's context names its two
ends along its long axis, so "the end of Ashcroft Grove" is a place.
"""
from __future__ import annotations

import inspect

from worlds.search.llm import tools
from worlds.search.llm.tools import axis_ends_rc, unmatched_query_tokens


def test_unmatched_tokens_are_the_words_no_text_carries():
    texts = ["parking lot asphalt", "residential road river road", "car white 0.9"]
    assert unmatched_query_tokens("reddish brown lot", texts) == ["reddish", "brown"]
    assert unmatched_query_tokens("river road", texts) == []
    assert unmatched_query_tokens("", texts) == []
    assert unmatched_query_tokens("car", iter(())) == ["car"]


def test_axis_ends_follow_the_orientation():
    box = [(0, 0), (0, 10), (4, 0), (4, 10)]
    lo, hi = axis_ends_rc(box, 90.0)  # E-W: ends differ in column
    assert lo[1] == 0 and hi[1] == 10
    lo, hi = axis_ends_rc(box, 0.0)  # N-S: ends differ in row
    assert lo[0] == 0 and hi[0] == 4
    assert axis_ends_rc([(1, 1)], 45.0) is None


def test_search_features_returns_the_note_on_an_empty_result():
    src = inspect.getsource(tools.search_features)
    assert "tokens_matching_nothing" in src and "text_query" in src
    ctx_src = inspect.getsource(tools.get_feature_context)
    assert '"ends_xy"' in ctx_src
