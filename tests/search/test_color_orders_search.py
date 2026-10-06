"""Colour orders search_features rows and never drops one.

A hard colour cut removes the ground truth when the pixel colour of the
target disagrees with the cue word, so a colour word leaves the text filter
and becomes a ranking signal weighted by ``color_conf``.
"""
from __future__ import annotations

from worlds.search.llm.tools.index import _color_rank, _matches, _split_color_words


def test_colour_words_leave_the_text_filter():
    text, colors = _split_color_words("white car")
    assert text == "car" and colors == {"white"}
    # a colour-only query filters nothing
    assert _split_color_words("Grey") == ("", frozenset({"grey"}))
    assert _split_color_words("parking lot") == ("parking lot", frozenset())


def test_a_car_of_another_colour_still_passes_the_filter():
    text, _ = _split_color_words("white car")
    assert _matches(text, "car gray 0.91 0.812")
    assert not _matches("white car", "car gray 0.91 0.812")  # the retired cut


def test_the_queried_colour_ranks_by_color_conf_and_never_below_zero():
    white = {"color": ["white 0.62 / gray 0.31"], "color_conf": ["0.812"]}
    gray = {"color": ["gray 0.91"], "color_conf": ["0.955"]}
    q = frozenset({"white"})
    assert _color_rank(q, white) == 0.812
    assert _color_rank(q, gray) == 0.0
    assert _color_rank(frozenset({"grey"}), gray) == 0.955
    assert _color_rank(q, None) == 0.0
    assert _color_rank(frozenset(), white) == 0.0
    # a colour match with no confidence still sorts above a non-match
    assert _color_rank(q, {"color": "white"}) > 0.0
