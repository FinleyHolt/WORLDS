"""Under ``--workers 2`` each worker's first episode flies to a scored end.

A freshly spawned worker's first compile starts its L Reasoners at once,
and each sizes its prompt with the served model's tokenizer. Threads that
import ``transformers`` together race (``cannot import name
'AutoTokenizer'``), and the episode would land ``crashed``, a scored zero no
resume flies again; a worker loads the tokenizer as it starts
(``cli._winit``), before any thread does.
"""

from __future__ import annotations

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
