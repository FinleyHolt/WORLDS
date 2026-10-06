"""A resume into the same run root flies only the episodes that root has not answered.

The run root is the unit of a run: its manifest refuses a resume under another
identity, and its ledger is the done-set. An episode with a scored row is done;
one whose only row is an infrastructure casualty is flown again. No other root
feeds the done-set, so a run's episodes and its rows never live apart.
"""

import json

import pytest

from benchmarks.citynav import episodes as _episodes
from benchmarks.citynav.run import cli


def test_the_done_set_carries_scored_rows_and_never_infra_ones(tmp_path):
    root = tmp_path / "run"
    root.mkdir()
    with (root / _episodes.EPISODES_JSONL).open("w") as fh:
        for row in (
            {"episode_id": "a::1#0", "status": "ok", "metrics": {"SR": 1}},
            {"episode_id": "c::3#2", "status": "crashed", "metrics": {"SR": 0}},
            {"episode_id": "b::2#1", "status": "infra"},
        ):
            fh.write(json.dumps(row) + "\n")
    assert cli._done_ids(root) == {"a::1#0", "c::3#2"}
    assert cli._done_ids(tmp_path / "missing") == set()


def test_no_other_root_feeds_the_done_set(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--skip-done", "output/old"])
    assert "unrecognized arguments: --skip-done" in capsys.readouterr().err
