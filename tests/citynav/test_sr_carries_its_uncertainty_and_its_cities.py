"""SR carries a Wilson interval, a bootstrap clustered by target, and its split by city.

Episodes share targets (one ``map_name`` and ``target_xy``), so an interval
that resamples episodes as if independent is too narrow; the clustered
bootstrap resamples targets. The city is the ``map_name`` before
``_block_``.
"""

from __future__ import annotations

import pytest

from benchmarks.citynav.analysis import arm_table, run_report
from tests.citynav.synthetic_run import episode, finish_run


def _root(tmp_path):
    # Two targets, two episodes each: one target always found, one never.
    for eid, sr, target, city in (("a1", 1, (0.0, 100.0), "birmingham"), ("a2", 1, (0.0, 100.0), "birmingham"),
                                  ("b1", 0, (50.0, 50.0), "cambridge"), ("b2", 0, (50.0, 50.0), "cambridge")):
        episode(tmp_path, eid, sr=sr, target_xy=target, map_name=f"{city}_block_3")
    return finish_run(tmp_path)


def test_the_interval_resamples_targets_and_the_cities_split(tmp_path, capsys):
    root = _root(tmp_path)
    r = run_report.report(root)
    lo, hi = r["SR_ci"]["wilson"]
    assert (round(lo, 3), round(hi, 3)) == (0.150, 0.850)
    # Resampling the two targets gives SR 0, 1/2 or 1; an episode bootstrap
    # would almost never reach either end.
    assert r["SR_ci"]["targets"] == 2
    assert r["SR_ci"]["clustered"] == [0.0, 1.0]
    assert r["by_city"] == {"birmingham": {"n": 2, "SR": 2}, "cambridge": {"n": 2, "SR": 0}}

    run_report.render(r)
    out = capsys.readouterr().out
    assert "SR 95% CI: Wilson 15.0-85.0%; target-clustered bootstrap 0.0-100.0% over 2 targets" in out
    assert "SR by city: birmingham 2/2 (100.0%)  cambridge 0/2 (0.0%)" in out


def test_the_arm_table_carries_both_intervals(tmp_path):
    row = arm_table.arm_row(_root(tmp_path))
    assert row["SR_wilson"] == "15.0-85.0"
    assert row["SR_clustered"] == "0.0-100.0"


def test_the_interval_is_reproducible(tmp_path):
    root = _root(tmp_path)
    assert run_report.report(root)["SR_ci"] == run_report.report(root)["SR_ci"]
    assert run_report.wilson(0, 0) == pytest.approx((float("nan"),) * 2, nan_ok=True)


def test_the_clustered_interval_does_not_depend_on_the_ledger_order():
    """The ledger lists episodes in the order workers finished them; the same
    outcomes in another order give the same interval."""
    import random
    from types import SimpleNamespace

    rng = random.Random(0)
    eps = [SimpleNamespace(row={"map_name": f"m{t % 3}" if t % 7 else None, "target_xy": [float(t), 0.0]},
                           metrics={"SR": rng.random() < 0.5})
           for t in range(60) for _ in range(1 + t % 9)]
    ledger = {str(i): a for i, a in enumerate(eps)}
    shuffled = list(ledger.items())
    rng.shuffle(shuffled)
    assert run_report.sr_interval(ledger) == run_report.sr_interval(dict(shuffled))
