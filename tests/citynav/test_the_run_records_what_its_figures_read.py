"""The run records what the figure readers read, for every arm, on the tiny bake.

Each stop's ``stop_round.json`` keeps the graph's deterministic checks its
sweep added (``sweep_records``), the only verifier the No-Examiner arm has;
``tests/search/test_sweep_checks_claims_on_a_built_graph.py`` holds what a
record carries. Vacuity floor: the episode flew at least one stop.
"""

from __future__ import annotations

import json

import pytest

from benchmarks.citynav.analysis import rows as _rows
from benchmarks.citynav.paths import REPO_ROOT


def _row(wire) -> tuple[dict, object]:
    (row,), undecodable = _rows.read_ledger(wire.out / "episodes.jsonl")
    assert undecodable == 0
    return row, wire.out / row["workdir"]


def _stops(attempt) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(attempt.glob("compile/turn_*/stop_*/stop_round.json"))]


@pytest.mark.parametrize("config", ["citynav.yaml", "abl/no_examiner.yaml"])
def test_every_stop_records_its_checks_in_both_arms(wire, config):
    assert wire.run("--config", str(REPO_ROOT / "configs" / config)) == 0
    _, attempt = _row(wire)
    stops = _stops(attempt)
    assert stops and all(isinstance(s["sweep_records"], list) for s in stops)
