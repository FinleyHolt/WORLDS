"""A ``--workers 2`` run flies each worker's first episode: that episode's
compile starts L = 5 Reasoners that each load the tokenizer at once, in a
freshly spawned process that has not imported ``transformers`` yet."""

import json

from benchmarks.citynav.analysis import rows as _rows
from benchmarks.citynav.run import cli


def test_each_workers_first_episode_flies(wire, tmp_path):
    split = tmp_path / "citynav" / "data" / "citynav" / "citynav_test_unseen.json"
    (row,) = json.loads(split.read_text())
    split.write_text(json.dumps([row, {**row, "ann_ids": [4], "object_ids": [12]}]))
    assert cli.main(["--limit", "2", "--workers", "2", "--out-dir", str(wire.out)]) == 0
    rows, _ = _rows.read_ledger(wire.out / "episodes.jsonl")
    assert [r["status"] for r in rows] == ["ok", "ok"], [r.get("error") for r in rows]
