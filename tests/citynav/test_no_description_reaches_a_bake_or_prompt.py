"""No CityRefer description reaches the features a block loads into the agent loop.

The operator's instruction is one item of a CityRefer object's description
list, so a catalogue row carrying ``description``/``descriptions`` would let a
Reasoner string-match the instruction back to the answer. The bake writes OSM
rows, which carry none; the runner's ``_assert_descriptions_wall``
(``benchmarks.citynav.run.block``) is the check at load, before any model
call, that walks every nested entry of a block's features and refuses the
block naming where the field sat. Vacuity floor: the
tiny bake's real features load through the same path and pass.
"""

from __future__ import annotations

import json
import shutil
from types import SimpleNamespace

import pytest

from benchmarks.citynav.run import block
from benchmarks.citynav.run import episode as rc
from worlds.search import SearchLoop

BLOCK = "birmingham_block_13"


def test_the_baked_features_pass_the_wall(on_tiny_bake):
    assets = rc.load_block_assets(BLOCK, 2.0)
    assert sum(len(rows) for rows in assets.base_features.values()) == 5
    assert rc.block_asset_problems(BLOCK, 2.0, reads_mask_cache=True) == []


@pytest.mark.parametrize("features, where", [
    ({"buildings": [{"name": "Timet", "descriptions": ["the grey shed"]}]}, "/buildings[0]"),
    ({"roads": [{"tags": {"description": "a lane"}}]}, "/roads[0]/tags"),
    ({"pois": [{"cells": [[1, 2]], "extra": [{"nested": {"descriptions": []}}]}]},
     "/pois[0]/extra[0]/nested"),
    ({"description": "at the top"}, ""),
])
def test_a_description_anywhere_in_the_features_is_refused_with_its_path(features, where):
    with pytest.raises(RuntimeError, match="descriptions-wall") as err:
        block._assert_descriptions_wall(features, "x_features.json")
    assert f"at x_features.json{where}:" in str(err.value)


def test_a_feature_named_description_by_its_value_is_not_a_leak():
    block._assert_descriptions_wall({"pois": [{"name": "description", "note": ["descriptions"]}]}, "f")


@pytest.fixture
def leaked(tiny_bake, tmp_path, monkeypatch):
    """A copy of the tiny bake whose block carries one CityRefer description,
    the runner pointed at it."""
    tiles = tmp_path / "tiles"
    shutil.copytree(tiny_bake.tiles, tiles)
    path = tiles / f"{BLOCK}_features.json"
    features = json.loads(path.read_text())
    features["buildings"][1]["descriptions"] = ["the industrial building called Timet"]
    path.write_text(json.dumps(features))
    monkeypatch.setenv("SEARCH_CITYNAV_TILES", str(tiles))
    monkeypatch.setenv("SEARCH_CITYNAV_RGBD_DIR", str(tiny_bake.rgbd))
    return tiles


def test_a_leaked_block_is_named_before_a_run_starts(leaked):
    (problem,) = rc.block_asset_problems(BLOCK, 2.0, reads_mask_cache=True)
    assert problem.startswith(f"{BLOCK}: meta/scene/features:")
    assert "descriptions-wall REGRESSION" in problem and "/buildings[1]" in problem


def test_a_leaked_block_never_reaches_a_model(leaked, monkeypatch, replay_cfg, citynav_row):
    compiled: list[str] = []
    monkeypatch.setattr(SearchLoop, "update_compile",
                        lambda self, **kw: compiled.append(kw["instruction"]))
    monkeypatch.setenv("SEARCH_COMPILE_WORKDIR", str(leaked.parent / "attempt"))
    rec = rc._run_episode(
        citynav_row("the industrial building called Timet", area="birmingham", block="13",
                    start=(1210.0, 1210.0), target=(1260.0, 1240.0)),
        SimpleNamespace(workdir=None), {BLOCK: [{}]}, replay_cfg, row_index=0,
    )
    assert compiled == []
    assert rec["error"].startswith("RuntimeError: CityRefer descriptions-wall REGRESSION")
    assert rec["metrics"]["SR"] == 0 and rec["metrics"]["steps_taken"] == 0
