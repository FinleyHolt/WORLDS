"""The tools say what they could not find, and where a long feature ends.

An empty search names the query words no feature carries, so the caller
drops a word instead of the anchor; a feature's context names its two
ends along its long axis, so "the end of Ashcroft Grove" is a place.
"""
from __future__ import annotations

import json

import pytest

from benchmarks.citynav.run import episode as rc
from benchmarks.citynav.paths import tile_stem
from worlds.search.llm.tools import ToolContext, axis_ends_rc, dispatch_tool, unmatched_query_tokens
from worlds.sws.graph import load_graph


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


@pytest.fixture
def block_13(on_tiny_bake) -> ToolContext:
    """The tools' context over the tiny bake's ``birmingham_block_13``, built
    as the compiler builds it for a Reasoner."""
    assets = rc.load_block_assets("birmingham_block_13", 2.0)
    return ToolContext(
        scene=assets.scene, grid_shape=assets.grid_shape, features=assets.base_features,
        graph=load_graph(tile_stem("birmingham_block_13")),
        tile_origin_xy=(assets.bounds.x_min, assets.bounds.y_min), cell_size_m=assets.cell_size_m,
    )


def test_an_empty_search_names_the_words_no_feature_carries(block_13):
    (note,) = json.loads(dispatch_tool(block_13, "search_features", {"query": "zebra aqueduct"}))
    assert note["tokens_matching_nothing"] == ["zebra", "aqueduct"]
    assert note["query"] == "zebra aqueduct" and "drop those words" in note["hint"]
    # Vacuity floor: a word a feature carries finds it, and no note rides along.
    (row,) = json.loads(dispatch_tool(block_13, "search_features", {"query": "Timet"}))
    assert (row["id"], row["name"]) == ("buildings_1", "Timet") and "note" not in row


def test_a_long_features_context_names_its_two_ends_in_world_metres(block_13):
    road = json.loads(dispatch_tool(block_13, "get_feature_context", {"feature_id": "roads_1"}))
    # The road runs from its south end (row 1, column 24) to its north end
    # (row 27, column 20): a north-south axis leaning west, 177 degrees.
    assert (road["long_axis_bearing"], road["long_axis_direction"]) == (177.1, "south")
    assert road["ends_xy"] == [[1241.0, 1255.0], [1253.0, 1203.0]]
