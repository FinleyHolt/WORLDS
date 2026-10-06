"""Table II pairs the K arms, reads the initial tour, and reads each episode's scored attempt only.

Every arm's row covers the same episodes: those every arm scored and, in every
arm, planned and judged. Requested objects and stops come from
``compile/turn_0000`` alone, so an extension's tour adds nothing; a re-flown
episode is read from the attempt the ledger scores, never from both attempt
directories; coverage reads the Judge's last pass. A candidate the reader
cannot place leaves its episode unresolved, which counts as uncovered; a bake
without the block refuses.
"""

from __future__ import annotations

import pytest

from benchmarks.citynav.analysis import candidate_coverage as cc
from benchmarks.citynav.tests.synthetic_run import episode, finish_run, manifest, write_json

MAP = "birmingham_block_0"
TARGET = (0.0, 100.0)


@pytest.fixture
def tiles(tmp_path):
    """A one-block bake: ``buildings_0`` 500 m from the target, ``buildings_1`` on it."""
    t = tmp_path / "tiles"
    write_json(t / f"{MAP}_meta.json",
               {"bounds": {"x_min": -1.0, "y_min": -1.0}, "cell_size_m": 2.0})
    # world = min + (index + 0.5) * cell: col 0.0, row 49.75 -> (0.0, 99.5).
    write_json(t / f"{MAP}_features.json", {"buildings": [
        {"centroid_col": 0.0, "centroid_row": 299.75},
        {"centroid_col": 0.0, "centroid_row": 49.75},
    ]})
    cc._tile.cache_clear()
    return t


def _attempt(root, eid, *, fids, stops, candidates, stamp="20260101_000000",
             extra_turn=False, passes=1, logged=None, judged=True):
    wd = episode(root, eid, sr=0, target_xy=TARGET, map_name=MAP, stamp=stamp)
    write_json(wd / "compile" / "turn_0000" / "tour.json", {
        "per_reasoner_plans": [
            {"observations": [{"observation": {"target_fid": f}} for f in plan]} for plan in fids
        ],
        "stops": [{"stop_id": f"stop_{i}"} for i in range(stops)],
    })
    if extra_turn:  # an extension's tour: never part of the initial tour
        write_json(wd / "compile" / "turn_0001" / "tour.json", {
            "per_reasoner_plans": [{"observations": [{"observation": {"target_fid": "x_9"}}]}],
            "stops": [{"stop_id": "s"}] * 7,
        })
    if not judged:
        return
    for k in range(passes):
        last = k == passes - 1
        record = {"alive_reasoner_candidates": {
            "0": [{"target_fid": f} for f in (candidates if last else ["buildings_0"])]
        }}
        if logged is not None:
            record["candidate_world_xy"] = logged
        write_json(wd / "flight" / "judge" / f"extension_{k:02d}.json", record)


def test_table_ii_pairs_the_arms_on_planned_and_judged_episodes(tmp_path, tiles, capsys):
    k1, k2 = tmp_path / "k1", tmp_path / "k2"

    # e0: K=1 asks for two objects and ranks the far building; K=2 asks for
    # three (one twice) and ranks the building on the target.
    _attempt(k1, "e0", fids=[["a_1", "buildings_0"]], stops=1, candidates=["buildings_0"],
             extra_turn=True)
    _attempt(k2, "e0", fids=[["a_1", "buildings_0"], ["buildings_0", "buildings_1"]], stops=2,
             candidates=["buildings_1"])
    # e1: K=1 ranks a detection it cannot place; K=2 ranks one the Judge
    # record placed on the target.
    _attempt(k1, "e1", fids=[["a_1"]], stops=1, candidates=["detected_0"])
    _attempt(k2, "e1", fids=[["a_1"], ["a_2"]], stops=1, candidates=["detected_3"],
             logged={"detected_3": [3.0, 98.0]})
    # e2: K=1 never judged, so neither arm reads it.
    _attempt(k1, "e2", fids=[["a_1"]], stops=1, candidates=[], judged=False)
    _attempt(k2, "e2", fids=[["a_1"]], stops=9, candidates=["buildings_1"])
    # e3: K=2 flew it twice; the earlier-started attempt is the scored one.
    _attempt(k1, "e3", fids=[["a_1"]], stops=1, candidates=["buildings_1"])
    _attempt(k2, "e3", fids=[["a_1"]], stops=1, candidates=["buildings_1"])
    _attempt(k2, "e3", fids=[["z_1", "z_2", "z_3", "z_4"]], stops=5, candidates=["buildings_0"],
             stamp="20260101_090000")
    # e4: two Judge passes; the second ranks the building on the target.
    _attempt(k1, "e4", fids=[["a_1"]], stops=1, candidates=["buildings_1"], passes=2)
    _attempt(k2, "e4", fids=[["a_1"]], stops=1, candidates=["buildings_0"], passes=2)
    finish_run(k1, manifest(search_env_flags={"SEARCH_STAGE2_KEEP_M": "1"}))
    finish_run(k2, manifest(search_env_flags={"SEARCH_STAGE2_KEEP_M": "2"}))

    t = cc.table([k1, k2], tiles)
    assert (t["shared"], t["paired"]) == (5, 4)
    one, two = t["arms"]
    assert one["K"] == "1" and two["K"] == "2"
    # e0, e1, e3, e4: K=1 requests 2, 1, 1, 1 objects over 1 stop each.
    assert (one["objects"], one["stops"]) == (1.25, 1.0)
    # K=2: 3, 2, 1, 1 objects; 2, 1, 1, 1 stops; e3's re-flown attempt unread.
    assert (two["objects"], two["stops"]) == (1.75, 1.25)
    # K=1 covers e3 and e4 (last pass); e0 misses; e1 unresolved.
    assert (one["covered"], one["unresolved"]) == (2, 1)
    # K=2 covers e0, e1 (logged xy) and e3; e4's last pass ranks the far building.
    assert (two["covered"], two["unresolved"]) == (3, 0)

    cc.render(t)
    out = capsys.readouterr().out
    assert "over the 4 episodes every arm planned and judged (of 5 every arm scored)" in out
    k1_line = next(line for line in out.splitlines() if " k1 " in line)
    assert k1_line.split()[2:] == ["1.25", "1.00", "50.0%", "25.0%"]


def test_no_paired_episode_refuses(tmp_path, tiles):
    k1 = tmp_path / "k1"
    _attempt(k1, "e0", fids=[["a_1"]], stops=1, candidates=[], judged=False)
    finish_run(k1)
    with pytest.raises(SystemExit, match="plan and a Judge record"):
        cc.table([k1], tiles)


def test_a_prior_fid_places_at_its_cell_centroid(tiles):
    assert cc.place_prior(tiles, MAP, "buildings_1") == (0.0, 99.5)
    assert cc.place_prior(tiles, MAP, "buildings_7") is None
    assert cc.place_prior(tiles, MAP, "detected_1") is None


def test_a_bake_without_the_block_refuses(tmp_path):
    k1 = tmp_path / "k1"
    _attempt(k1, "e0", fids=[["a_1"]], stops=1, candidates=["buildings_1"])
    finish_run(k1)
    cc._tile.cache_clear()
    with pytest.raises(SystemExit, match="birmingham_block_0_features.json .* pass --tiles"):
        cc.table([k1], tmp_path / "another_bake")
