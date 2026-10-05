"""The cost block reports Table III's statistics: means, medians and sums over stated sets.

Input and generated tokens are per-episode MEANS over the episodes that carry
a token record; requests (and tokens) also print as MEDIANS over those same
episodes, the true median at an even count; worker hours are the SUM of every
scored episode's wall clock. An episode without a token record leaves the
token statistics and is counted, never averaged in as zero.
"""

from __future__ import annotations

import pytest

from benchmarks.citynav.analysis import rows, run_report
from benchmarks.citynav.tests.synthetic_run import episode


def _usage(prompt: int, completion: int, requests: int) -> dict:
    return {"prompt_tokens": prompt, "completion_tokens": completion, "requests": requests}


def test_means_medians_and_sums_each_over_their_own_set(tmp_path, capsys):
    episode(tmp_path, "e0", sr=1, usage=_usage(100_000, 10_000, 1), wall_s=3600.0)
    episode(tmp_path, "e1", sr=0, usage=_usage(200_000, 20_000, 2), wall_s=1800.0)
    episode(tmp_path, "e2", sr=1, usage=_usage(900_000, 90_000, 10), wall_s=1800.0)
    episode(tmp_path, "e3", sr=0, usage=_usage(400_000, 40_000, 11), wall_s=3600.0)
    # An episode with no token record: in worker hours, out of the token stats.
    episode(tmp_path, "e4", sr=0, wall_s=3600.0)

    picked, _ = rows.load_attempts(tmp_path)
    c = run_report.cost(picked)
    assert (c.scored, c.usage_n, c.wall_n) == (5, 4, 5)
    # Mean over the four with a record, not over five.
    assert c.prompt_mean == pytest.approx(400_000)
    assert c.completion_mean == pytest.approx(40_000)
    # True medians at an even count: (200k + 400k) / 2 and (2 + 10) / 2.
    assert c.prompt_median == pytest.approx(300_000)
    assert c.requests_median == pytest.approx(6.0)
    assert c.worker_h == pytest.approx(4.0)
    assert (c.prompt_total, c.requests_total) == (1_600_000, 24)

    run_report.report(tmp_path)
    out = capsys.readouterr().out
    assert "cost per episode: mean input=400.0k generated=40.0k  median input=300,000 generated=30,000 requests=6" in out
    assert "cost totals: worker h=4" in out


def test_a_restriction_reads_cost_over_the_restricted_episodes(tmp_path):
    episode(tmp_path, "e0", sr=1, usage=_usage(100, 10, 1), wall_s=3600.0)
    episode(tmp_path, "e1", sr=1, usage=_usage(900, 90, 9), wall_s=7200.0)
    picked, _ = rows.load_attempts(tmp_path)
    c = run_report.cost({k: v for k, v in picked.items() if k == "e1"})
    assert (c.usage_n, c.prompt_mean, c.requests_median, c.worker_h) == (1, 900, 9, 2.0)
