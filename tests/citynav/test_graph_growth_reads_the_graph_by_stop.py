"""``graph_growth`` reads the detected-node counts the rows carry, per arm.

The mean at stop i is over the episodes that folded at least i + 1 frames;
the end distribution is over every scored episode, an abort (no per-stop
list) at its row's count, but a crash, whose row records no graph, is
counted apart. ``--episodes-of`` restricts the read, and
``--json`` prints the same numbers. Vacuity floor: three episodes of
different lengths, one of them an abort, and a crash. The classes of the
detected nodes at the end are read off each attempt's ``run/graph.json``.
"""

from __future__ import annotations

import json

import pytest

from benchmarks.citynav.analysis import graph_growth
from tests.citynav.synthetic_run import episode, finish_run, write_json


def _graph(workdir, classes: list[str]) -> None:
    write_json(workdir / "run" / "graph.json",
               {f"detected_{i}": [float(i), 0.0, c] for i, c in enumerate(classes)})


def _arm(root):
    _graph(episode(root, "a", sr=1, metrics={"detected_nodes": 3, "detected_nodes_by_stop": [1, 3]}),
           ["car", "car", "tree"])
    _graph(episode(root, "b", sr=0, metrics={"detected_nodes": 5, "detected_nodes_by_stop": [2, 4, 5]}),
           ["car", "van", "van", "van", "tree"])
    episode(root, "abort", sr=0, steps=0, metrics={"detected_nodes": 0})
    _graph(episode(root, "crash", sr=0, status="crashed", metrics={"detected_nodes": 0}), ["bus"])
    return finish_run(root)


def test_the_panel_is_the_mean_by_stop_and_the_end_distribution(tmp_path, capsys):
    root = _arm(tmp_path / "full")
    assert graph_growth.main([str(root), "--json"]) == 0
    (panel,) = json.loads(capsys.readouterr().out)
    assert (panel["episodes"], panel["crashed_left_out"]) == (3, 1)
    assert panel["by_stop"] == [
        {"stop": 0, "episodes": 2, "mean": 1.5},
        {"stop": 1, "episodes": 2, "mean": 3.5},
        {"stop": 2, "episodes": 1, "mean": 5.0},
    ]
    assert panel["end"] == {"mean": pytest.approx(8 / 3), "median": 3, "max": 5,
                            "histogram": {"0": 1, "3": 1, "5": 1}}
    assert panel["by_class"] == {"car": 3, "van": 3, "tree": 2}
    assert graph_growth.main([str(root)]) == 0
    out = capsys.readouterr().out
    assert ("detected nodes at the end over 3 episodes (1 crashed left out): mean 2.67, median 3, max 5"
            in out)
    assert "  by class: car 3, van 3, tree 2" in out


def test_episodes_of_restricts_the_read(tmp_path, capsys):
    root = _arm(tmp_path / "full")
    other = tmp_path / "other"
    episode(other, "b", sr=0, metrics={"detected_nodes": 0})
    finish_run(other)
    assert graph_growth.main([str(root), "--episodes-of", str(other), "--json"]) == 0
    (panel,) = json.loads(capsys.readouterr().out)
    assert panel["episodes"] == 1 and panel["end"]["max"] == 5 and len(panel["by_stop"]) == 3


def test_a_row_without_its_end_count_is_refused(tmp_path):
    episode(tmp_path, "a", sr=1)
    finish_run(tmp_path)
    with pytest.raises(SystemExit, match="carries no metrics.detected_nodes"):
        graph_growth.main([str(tmp_path)])
