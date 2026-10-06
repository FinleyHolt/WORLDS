"""The ledger's writer and the pick's reader keep each rule they state.

``benchmarks.citynav.episodes`` writes: rows made strict JSON (a non-finite
float is absent, at any depth), an attempt's ``episode.json`` into a
directory it creates, the shard a ``(seed, offset, limit)`` names, and every
row on a line of its own, whatever cut line a killed writer left.
``benchmarks.citynav.analysis.rows`` reads: an episode's id off its metrics
first, the attempt's start stamp off its workdir (an unstamped attempt sorts
first), the FIRST complete attempt by start time whatever order the ledger
holds, and with none complete the LAST attempt carrying metrics, then the
last at all; a blank line is no line, a JSON value that is not an object is
an undecodable one; and the line every reader prints for a root.
"""

from __future__ import annotations

import json
import math

import pytest

from benchmarks.citynav import episodes
from benchmarks.citynav.analysis import rows


def test_a_row_is_made_strict_json_at_every_depth():
    row = {"a": math.inf, "b": [math.nan, 1.5, (2.0, -math.inf)], "c": {"d": {"e": -math.inf}}, "f": "x"}
    assert episodes.strict(row) == {"a": None, "b": [None, 1.5, [2.0, None]], "c": {"d": {"e": None}}, "f": "x"}


def test_an_attempt_lands_its_episode_json_into_a_directory_it_makes(tmp_path):
    workdir = tmp_path / "run" / "citynav_20260101_000000_ep"
    episodes.write_episode_json(workdir, {"episode_id": "ep", "metrics": {"NE": math.inf}})
    assert json.loads((workdir / episodes.EPISODE_JSON).read_text()) == {"episode_id": "ep", "metrics": {"NE": None}}
    assert not list(workdir.glob("*.tmp"))


@pytest.mark.parametrize("offset, limit, want", [
    (0, 0, 10), (1, 0, 9), (0, 1, 1), (1, 1, 1), (8, 5, 2), (10, 3, 0),
])
def test_offset_and_limit_cut_the_shuffled_list(offset, limit, want):
    full = episodes.select_shard(list(range(10)), seed=3, offset=0, limit=0)
    picked = episodes.select_shard(list(range(10)), seed=3, offset=offset, limit=limit)
    assert len(picked) == want
    assert picked == full[offset: offset + limit if limit else None]


def test_an_episode_id_is_read_off_its_metrics_first():
    assert rows.episode_id({"metrics": {"episode_id": "m"}, "episode_id": "r"}) == "m"
    assert rows.episode_id({"episode_id": "r"}) == "r"
    assert rows.episode_id({"metrics": {}}) is None


def test_an_attempt_without_a_stamp_sorts_before_every_stamped_one(tmp_path):
    assert rows.attempt_stamp({"workdir": "citynav_20260102_030405_ep"}) == "20260102_030405"
    assert rows.attempt_stamp({"workdir": "elsewhere"}) == ""
    assert rows.attempt_stamp({}) == ""
    ledger = tmp_path / "episodes.jsonl"
    _write(ledger, [
        {"episode_id": "e", "status": "ok", "metrics": {"SR": 1}, "workdir": "citynav_20260102_000000_e"},
        {"episode_id": "e", "status": "ok", "metrics": {"SR": 0}, "workdir": "moved_by_hand"},
    ])
    attempts, _ = rows.read_attempts(ledger)
    (picked,) = rows.pick_attempts(attempts).values()
    assert picked.metrics == {"SR": 0}  # the unstamped attempt counts as the earliest


def _write(path, lines) -> None:
    path.write_text("".join((line if isinstance(line, str) else json.dumps(line)) + "\n" for line in lines))


def test_the_first_complete_attempt_by_start_wins_whatever_order_it_landed_in(tmp_path):
    ledger = tmp_path / "episodes.jsonl"
    _write(ledger, [
        {"episode_id": "e", "status": "ok", "metrics": {"SR": 1}, "workdir": "citynav_20260101_120000_e"},
        {"episode_id": "e", "status": "ok", "metrics": {"SR": 0}, "workdir": "citynav_20260101_090000_e"},
    ])
    attempts, _ = rows.read_attempts(ledger)
    assert rows.pick_attempts(attempts)["e"].metrics == {"SR": 0}


def test_with_no_complete_attempt_the_last_carrying_metrics_then_the_last_at_all(tmp_path):
    ledger = tmp_path / "episodes.jsonl"
    _write(ledger, [
        {"episode_id": "m", "status": "crashed", "metrics": {"SR": 0, "n": 1}, "workdir": "citynav_20260101_000001_m"},
        {"episode_id": "m", "status": "crashed", "metrics": {"SR": 0, "n": 2}, "workdir": "citynav_20260101_000002_m"},
        {"episode_id": "m", "status": "ok", "workdir": "citynav_20260101_000003_m"},
        {"episode_id": "n", "status": "ok", "note": 1, "workdir": "citynav_20260101_000001_n"},
        {"episode_id": "n", "status": "ok", "note": 2, "workdir": "citynav_20260101_000002_n"},
        {"episode_id": "n", "status": "ok", "note": 3, "workdir": "citynav_20260101_000003_n"},
    ])
    attempts, _ = rows.read_attempts(ledger)
    picked = rows.pick_attempts(attempts)
    assert picked["m"].metrics == {"SR": 0, "n": 2}
    assert picked["n"].row["note"] == 3


def test_a_blank_line_is_no_line_and_a_non_object_is_undecodable(tmp_path):
    ledger = tmp_path / "episodes.jsonl"
    _write(ledger, [{"episode_id": "a"}, "", "   ", "[1, 2]", "7", {"episode_id": "b"}])
    parsed, undecodable = rows.read_ledger(ledger)
    assert [r["episode_id"] for r in parsed] == ["a", "b"] and undecodable == 2


def test_the_selection_line_names_selected_beside_scored():
    read = rows.Scored(root=None, episodes={"a": None}, stats=None, replicates=0, manifest={},
                       only=None, selected=3, shortfall=None)
    assert rows.selection_line(read) == "scored 1 of 3 selected"
    unknown = rows.Scored(root=None, episodes={}, stats=None, replicates=0, manifest={},
                          only=None, selected=None, shortfall="why")
    assert rows.selection_line(unknown) == "scored 0 of ? selected  *** PARTIAL (--allow-partial): why ***"


def test_json_is_printed_sorted_and_indented(capsys):
    rows.print_json({"b": 1, "a": [2]})
    assert capsys.readouterr().out == '{\n  "a": [\n    2\n  ],\n  "b": 1\n}\n'


@pytest.mark.parametrize("extra, named", [
    (["x1", "x2", "x3"], "(x1, x2, x3)"),
    (["x1", "x2", "x3", "x4"], "(x1, x2, x3, ...)"),
])
def test_unselected_episodes_are_named_three_at_a_time(tmp_path, extra, named):
    ledger = tmp_path / "episodes.jsonl"
    _write(ledger, [{"episode_id": e, "status": "ok", "metrics": {"SR": 1}} for e in ["e0", *extra]])
    (tmp_path / "run_manifest.json").write_text(json.dumps({"selection": {"episode_ids": ["e0"]}}))
    read = rows.load_scored(tmp_path, allow_partial=True)
    assert f"and {len(extra)} scored episodes it does not select {named}" in read.shortfall
    assert set(read.episodes) == {"e0"}


def test_a_count_only_manifest_names_infra_and_never_landed_episodes_apart(tmp_path):
    ledger = tmp_path / "episodes.jsonl"
    _write(ledger, [
        {"episode_id": "e0", "status": "ok", "metrics": {"SR": 1}},
        {"episode_id": "e1", "status": "infra", "error": "ConnectError"},
    ])
    (tmp_path / "run_manifest.json").write_text(json.dumps({"selection": {"episodes_n": 4}}))
    with pytest.raises(SystemExit, match=r"scores 1 of the 4 episodes its manifest selects: 1 only ever "
                                         r"infrastructure casualties \(ConnectError=1\), 0 landed without "
                                         r"an SR, 2 never landed a readable row"):
        rows.load_scored(tmp_path)


def test_the_read_types_are_frozen():
    """The pick hands every reader the same objects: none can amend one."""
    import dataclasses

    attempt = rows.Attempt("e", {}, {}, "", 0, True)
    stats = rows.ReadStats(rows=0, keyed=0, no_metrics=0, crashed=0, infra=0,
                           infra_episodes=frozenset(), undecodable=0)
    read = rows.Scored(root=None, episodes={}, stats=stats, replicates=0, manifest={}, only=None,
                       selected=0, shortfall=None)
    for obj, field in ((attempt, "complete"), (stats, "infra"), (read, "selected")):
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(obj, field, 1)


def test_an_episodes_of_root_must_be_whole_unless_told(tmp_path):
    _write(tmp_path / "episodes.jsonl", [{"episode_id": "e0", "status": "ok", "metrics": {"SR": 1}}])
    (tmp_path / "run_manifest.json").write_text(json.dumps({"selection": {"episode_ids": ["e0", "e1"]}}))
    with pytest.raises(SystemExit, match="scores 1 of the 2"):
        rows.episodes_of(tmp_path)
    assert rows.episodes_of(tmp_path, allow_partial=True) == {"e0"}
    assert rows.episodes_of(None) is None


def test_a_cut_last_line_loses_only_its_own_row(tmp_path):
    """A worker killed mid-append leaves a cut last line; the next append
    starts a line of its own instead of gluing onto it, so the next
    episode's completed row is read, and only the cut one is lost."""
    from benchmarks.citynav.run import cli

    episodes.append_row(tmp_path, {"episode_id": "A", "status": "ok", "metrics": {"SR": 1}})
    cut = json.dumps({"episode_id": "B", "status": "ok", "metrics": {"SR": 0}})
    with (tmp_path / episodes.EPISODES_JSONL).open("a") as fh:
        fh.write(cut[: len(cut) // 2])
    episodes.append_row(tmp_path, {"episode_id": "C", "status": "ok", "metrics": {"SR": 1}})
    parsed, undecodable = rows.read_ledger(tmp_path / episodes.EPISODES_JSONL)
    assert [r["episode_id"] for r in parsed] == ["A", "C"] and undecodable == 1
    assert cli._done_ids(tmp_path) == {"A", "C"}
