"""run_report prints what the transport, the segmenter and the deadline cost a run.

The rows count what a flaky serve cost each episode without failing it
(Reasoners the compile lost, stop rounds lost, stop results the round
deadline discarded, SAHI tiles the segmenter never answered, calls the serve
outlasted, attempts that timed out, attempts the transport retried), and a
count no reader prints is
invisible. ``run_report`` prints each one's total and the episodes it
touched, then SR over the episodes nothing was lost in and over the ones no
transport fault touched at all: if those move against the headline, the
weather moved the number. Vacuity floor: every counter is nonzero on some
episode and the subsets differ from the whole.
"""

from __future__ import annotations

import json

from benchmarks.citynav.analysis import run_report
from tests.citynav.synthetic_run import NO_USAGE, episode, finish_run


def _run(root) -> None:
    episode(root, "clean_hit", sr=1)
    episode(root, "clean_miss", sr=0)
    episode(root, "lost_reasoners", sr=0, metrics={"reasoners_lost_to_transport": 4})
    episode(root, "lost_round_and_tiles", sr=0,
            metrics={"stop_rounds_lost_to_transport": 2, "sam_tiles_failed": 3})
    episode(root, "late", sr=1, metrics={"late_stop_results": 5})
    episode(root, "outlasted", sr=1, usage={**NO_USAGE, "transport_failures": 2, "transport_retries": 12})
    episode(root, "rode_it_out", sr=1, usage={**NO_USAGE, "transport_retries": 3, "timed_out": 2})
    finish_run(root)


def test_every_transport_counter_and_the_sensitivity_lines_print(tmp_path, capsys):
    _run(tmp_path)
    assert run_report.main([str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "SR = 4/7 (57.1%)" in out
    assert ("transport and deadline costs (total, episodes): reasoners lost to transport=4 (1)  "
            "stop rounds lost to transport=2 (1)  late stop results=5 (1)  SAHI tiles failed=3 (1)  "
            "calls the serve outlasted=2 (1)  attempts timed out=2 (1)  attempts retried=15 (2)") in out
    assert "SR over the 3 episodes nothing was lost in = 2/3 (66.7%)" in out
    assert "SR over the 2 episodes no transport fault touched = 1/2 (50.0%)" in out


def test_the_counters_ride_in_the_json(tmp_path, capsys):
    _run(tmp_path)
    assert run_report.main([str(tmp_path), "--json"]) == 0
    (r,) = json.loads(capsys.readouterr().out)
    costs = r["transport_costs"]
    assert costs["counters"]["sam_tiles_failed"] == {"total": 3, "episodes": 1}
    assert costs["counters"]["transport_retries"] == {"total": 15, "episodes": 2}
    assert costs["counters"]["timed_out"] == {"total": 2, "episodes": 1}
    assert costs["nothing_lost"] == {"n": 3, "SR": 2}
    assert costs["untouched"] == {"n": 2, "SR": 1}
