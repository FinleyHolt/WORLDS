"""The run records what the figure readers read, for every arm, on the tiny bake.

Each stop's ``stop_round.json`` keeps the graph's deterministic checks its
sweep added (``sweep_records``), the only verifier the No-Examiner arm has;
``tests/search/test_sweep_checks_claims_on_a_built_graph.py`` holds what a
record carries. ``run/graph.json`` places every detected node as the last
fold left it (``{fid: [x, y, class, observation_count, confidence]}``), so a
reader can place any detection the Examiner graded, and a crash after the
sweep keeps it; the row counts the detected nodes after each fold
(``metrics.detected_nodes_by_stop``), the frames it segmented
(``metrics.sam_frames``) and Phase A's wall, render, segment and fold
(``metrics.perception_s``). Vacuity floor: the episode flew at
least one stop and the graph holds the detection the row counts.
"""

from __future__ import annotations

import json
import math

import pytest

from benchmarks.citynav.analysis import rows as _rows
from benchmarks.citynav.paths import REPO_ROOT
from benchmarks.citynav.run import episode as rc


def _row(wire) -> tuple[dict, object]:
    (row,), undecodable = _rows.read_ledger(wire.out / "episodes.jsonl")
    assert undecodable == 0
    return row, wire.out / row["workdir"]


def _stops(attempt) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(attempt.glob("compile/turn_*/stop_*/stop_round.json"))]


@pytest.mark.parametrize("config", ["citynav.yaml", "abl/no_examiner.yaml"])
def test_every_stop_records_its_checks_in_both_arms(wire, config):
    assert wire.run("--config", str(REPO_ROOT / "configs" / config)) == 0
    row, attempt = _row(wire)
    stops = _stops(attempt)
    assert stops and all(isinstance(s["sweep_records"], list) for s in stops)
    m = row["metrics"]
    _check_graph(attempt, m["detected_nodes"])
    by_stop = m["detected_nodes_by_stop"]
    assert len(by_stop) == len(stops) and by_stop[-1] == m["detected_nodes"]
    assert by_stop == sorted(by_stop)
    assert m["sam_frames"] == len(stops) and 0.0 < m["perception_s"] < m["wall_s"]


def _check_graph(attempt, detected_nodes: int) -> None:
    graph = json.loads((attempt / "run" / "graph.json").read_text())
    assert len(graph) == detected_nodes >= 1
    for fid, (x, y, cls, n_obs, conf) in graph.items():
        assert fid.startswith("detected_") and isinstance(cls, str) and cls
        assert math.isfinite(x) and math.isfinite(y) and n_obs >= 1 and 0.0 <= conf <= 1.0


def test_a_crash_after_the_sweep_keeps_the_graph(wire, monkeypatch):
    def _raise(**_kw):
        raise ValueError("bad score")

    monkeypatch.setattr(rc, "finish_episode", _raise)
    wire.run()  # exits 1: no episode flew to a scored end
    row, attempt = _row(wire)
    assert row["status"] == "crashed"
    assert json.loads((attempt / "run" / "graph.json").read_text())
